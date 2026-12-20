"""Candidates for every place of one label: looked up several ways, ranked by the label itself.

    from georef.candidates.retrieve import retrieve
    result = retrieve([("Villa Gantina", "Villa Gantina"), ("Carnia", "Carnia")])
    result["Villa Gantina"][0].name          # 'Villa Santina'

1. Views. Each place is looked up as
     exact     the whole query (or its compact form, spaces removed), and the label's own
               spelling when the parser mended it;
     core      without the feature word, on either side: the query's core against the
               gazetteer ("Valle del Piave" -> "piave"), the query against the cores of
               gazetteer names ("fusaro" -> "Lago del Fusaro"), and core against core
               ("monte Giaf" -> "Cima di Giaf"). A core hit is never a settlement or an
               administrative unit: those are named by their whole name;
     fuzzy     the whole query within its edit budget (`search.edit_budget`);
     trim      the query with words dropped from one end ("Hungaria centralis" ->
               "hungaria"); the more words dropped, the weaker;
     extend    gazetteer names holding every word of the query ("Crea" -> "Serralunga di
               Crea"); the more words added, the weaker;
     fuzzy-core the core within its edit budget;
     fuzzy-wide when the label's countries hold no exact reading, one edit more inside
               them, brute force, kept only within `WIDE_KM` of the label's other places
               ("Derm" beside Mechili: Derna).
2. Context. The label's coarse places settle where the label is: each place votes for the
   countries its exact readings lie in (a country named outright counts most, a
   first- or second-level unit next), the countries with the most votes are the context,
   and the units named exactly inside them narrow it to regions and provinces. A two- or
   three-letter capital code ("MS", "TN") is a second-level unit code. A place never
   votes for its own context: each place is ranked by the votes of the others, so a lone
   name cannot vouch for itself ("Como" for the Comoros it is an alias of).
3. Rank, never by population: inside the label's units first, then how the hit was found
   (the order above), then how near it lies to the other places of the label, then the
   method's cost (edits, words dropped or added), then whether the place's class fits its
   feature word, then the kind of place (`KIND`). A country or unit that contains another
   place of the label counts as inside the context and next to it; a feature GeoNames
   gives no admin codes (a pass, a river) takes the context of a place of the label
   within `BESIDE_KM`.

Each place keeps up to `top` candidates; every view that found anything keeps two seats.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

from georef.candidates import extents, features, index, italy, search
from georef.candidates.hints import Hints

METHODS = ("exact", "core", "fuzzy", "trim", "extend", "fuzzy-core", "fuzzy-wide")
COUNTRY_CODES = ("PCLI", "PCLD", "PCLF", "PCLS", "PCLIX", "PCL", "PCLH", "TERR")
UNIT_CODES = ("ADM1", "ADM2", "ADM1H", "ADM2H")
#: The last tie-break, for a bare name with nothing else to tell its readings apart: a
#: settlement or unit before a natural landform/water/forest feature, before a broad area
#: or park (`L`), before a spot feature (`S`), road (`R`), or undersea feature (`U`).
KIND = {"P": 0, "A": 0, "T": 1, "H": 1, "V": 1, "L": 2}
#: Leading definite articles commonly dropped after prepositions in Italian/French labels
#: ("Tra Serra e Montemarcello" = La Serra, "a Spezia" = La Spezia, "d'Aquila" = L'Aquila).
LEADING_ARTICLES = ("la", "il", "lo", "le", "gli", "li", "l", "sa", "su")
ADD_ARTICLES = ("la", "il", "lo", "le", "l")
PARK_FCODES = ("PRK", "RESN", "RESF", "FRST")
#: Modern commercial/urban POI codes that should never match herbarium locality names
#: unless the label explicitly names that kind of spot/facility (`fit == 0`).
SKIP_COMMERCIAL_FCODES = frozenset({"HTL", "REST", "MALL", "STDM", "AIRP", "CMPRF", "CARN", "PRKG"})
#: Compass/directional modifiers and abbreviations that modify a place ('Sardegna Orientale',
#: 'Sardegna Merid.') rather than naming a standalone settlement ('Merid' in Canada).
COMPASS_WORDS = frozenset({
    "nord", "sud", "est", "ovest", "north", "south", "east", "west",
    "ne", "nw", "se", "sw", "no", "so",
    "orientale", "occidentale", "settentrionale", "meridionale", "centrale",
    "orient", "occ", "sett", "merid", "or",
    "superiore", "inferiore",
})
#: General multilingual positional/relational prefixes on mountains and features
#: ('Pie di <Mountain>', 'Ai piedi di <Mountain>', 'Pied de <Mountain>', 'Foot of <Mountain>',
#: 'Vetta di <Peak>', 'Croce di <Peak>', 'Piano basale <Mountain>'): used to probe the
#: underlying feature core when the full compound is absent from gazetteers.
_POS_PREFIX_RE = re.compile(
    r"^(?:ai\s+piedi\s+(?:di|del|della|dello|dei|degli|delle|d)\s+|"
    r"pie\s+(?:di|del|della|dello|dei|degli|delle|d)\s+|"
    r"pie\s+|pied\s+(?:de|du|de\s+la|des|d)\s+|foot\s+of\s+(?:the\s+)?|"
    r"piano\s+basale\s+(?:di|del|della|dello|d)?\s*|"
    r"(?:vetta|sommita|pendici|versante|croce)\s+(?:di|del|della|dello|dei|degli|delle|d)\s+)",
    re.I,
)

#: Period-marked geographic abbreviations expanded from raw text only (prevents 'Rif.' from
#: colliding with the Afrikaans/Arabic stream head 'rif' and 'I.' from colliding with Italian
#: plural definite article 'i').
_PERIOD_ABBREVS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\s*I\.\s+(.+)$"), "isola"),
    (re.compile(r"^\s*Rif\.\s+(.+)$", re.I), "rifugio"),
)
ABBREV_PREFIXES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("m", "te"), ("monte",)),
    (("mte",), ("monte",)),
    (("m", "ti"), ("monti",)),
    (("mti",), ("monti",)),
    (("m",), ("monte", "monti")),
    (("p", "ta"), ("punta",)),
    (("pta",), ("punta",)),
    (("p",), ("punta", "passo", "poggio")),
    (("c", "po"), ("capo",)),
    (("prov",), ("provincia di", "provincia")),
    (("v",), ("valle", "val")),
    (("is",), ("isola",)),
    (("f", "me"), ("fiume",)),
    (("t", "te"), ("torrente",)),
    (("s", "ta"), ("santa",)),
    (("sta",), ("santa",)),
    (("s",), ("san", "santa", "sant", "santu")),
)


def _expand_abbrevs(key: str) -> list[str]:
    """Return deterministic Italian abbreviation expansions of a folded query key."""
    toks = key.split()
    if len(toks) < 2:
        return []
    out: list[str] = []
    # Leading abbreviation ("m te tului" -> "monte tului", "s antioco" -> "sant antioco").
    for pref, reps in ABBREV_PREFIXES:
        n = len(pref)
        if len(toks) > n and tuple(toks[:n]) == pref:
            rest = " ".join(toks[n:])
            if len(rest) >= 3:
                for rep in reps:
                    cand = f"{rep} {rest}"
                    if cand != key and cand not in out:
                        out.append(cand)
            break
    # Interior "s" ("stagno di s gilla" -> "stagno di santa gilla", "ponte s paolo",
    # "nughedu di s niccolo" -> "nughedu san niccolo").
    if "s" in toks[1:-1]:
        idx = toks.index("s", 1, len(toks) - 1)
        for rep in ("san", "santa", "sant", "santu"):
            cand = " ".join(toks[:idx] + [rep] + toks[idx + 1:])
            if cand != key and cand not in out:
                out.append(cand)
            if idx >= 2 and toks[idx - 1] == "di":
                no_di = " ".join(toks[:idx - 1] + [rep] + toks[idx + 1:])
                if no_di != key and no_di not in out:
                    out.append(no_di)
    return out
#: Strength of a method: within a context level, a stronger method ranks first whatever
#: the distance; within a tier, nearness comes before the method.
TIER = {"exact": 0, "core": 0, "fuzzy": 1, "trim": 1, "extend": 2, "fuzzy-core": 2,
        "fuzzy-wide": 2}
#: An extra-edit hit inside the label's countries must lie this close to one of the
#: label's other places, when it has any: one more edit finds many lookalikes.
WIDE_KM = 100
#: A name of fewer letters than this votes for no country (two-letter codes excepted).
MIN_VOTE_LETTERS = 4
TOP = 20
SEATS = 2
NEAR_KM = (15, 60, 250)
BESIDE_KM = 50


@dataclass
class Candidate:
    geonameid: int
    name: str
    matched: str
    method: str
    edits: int
    lat: float
    lon: float
    fclass: str | None
    fcode: str | None
    cc: str | None
    admin1: str | None
    admin2: str | None
    elevation: int | None
    historic: bool
    context: int = 3        # 0 in a named second-level unit, 1 in a named region, 2 in a
                            # context country, 3 no context, 4 outside the context
    fit: int = 1            # 0 class fits the feature word, 1 no feature word, 2 does not fit
    km: float | None = None  # to the nearest other place of the label
    alias: bool = False     # reached through an alternate name, not the main name
    hinted: int = 1         # 0 in a country the weak hints favour (`hints.Hints.weak`)
    source: str = "geonames"    # geonames | osm | overture | wikidata (Italy only)
    source_id: str = ""         # upstream id for non-GeoNames Italy rows
    extent_km: float | None = None                      # real polygon diameter (km), Italy only
    bbox: tuple[float, float, float, float] | None = None  # (ymin, xmin, ymax, xmax), Italy only
    extent_source: str = ""     # polygon source id when enriched on a GeoNames IT row
    ocr_cost: float = 0.0       # OCR-weighted edit distance for fuzzy matches

    @property
    def rank_key(self) -> tuple:
        near = 3 if self.km is None else sum(self.km > d for d in NEAR_KM)
        src_rank = 0 if self.source == "geonames" else 1
        cost = (self.ocr_cost if self.method in ("fuzzy", "fuzzy-core", "fuzzy-wide")
                else float(self.edits))
        return (self.context, TIER[self.method], self.hinted, near, METHODS.index(self.method),
                cost, self.fit, self.alias, KIND.get(self.fclass, 3), src_rank,
                self.geonameid)


@dataclass
class Context:
    countries: set[str] = field(default_factory=set)
    admin1: set[tuple[str, str]] = field(default_factory=set)
    admin2: set[tuple[str, str, str]] = field(default_factory=set)
    votes: dict[str, float] = field(default_factory=dict)

    def level(self, c: Candidate) -> int:
        if not self.countries:
            return 3
        if (c.cc, c.admin1, c.admin2) in self.admin2:
            return 0
        # A unit the context lies inside is in context too: the region of a named province.
        if c.fcode in UNIT_CODES and c.admin2 is None and (c.cc, c.admin1) in {
                (cc, a1) for cc, a1, _ in self.admin2}:
            return 0
        if (c.cc, c.admin1) in self.admin1:
            return 1
        return 2 if c.cc in self.countries else 4


def _tokens(key: str) -> list[str]:
    return key.split()


def views(query: str, text: str | None = None, vocab=None) -> list[tuple[str, str]]:
    """(method, key) pairs to look a place up by, deduplicated, in METHODS order."""
    vocab = vocab or features.vocabulary()
    raw = [query] + ([text] if text and text != query else [])
    keys = [k for pair in index.query_keys([r.replace("*", "") for r in raw]) for k in pair]
    main = keys[0] if keys else ""
    # A 1-letter fragment ('P.', 'M.') or bare directional modifier ('Merid.', 'Orientale')
    # is never a standalone place name.
    if sum(ch.isalpha() for ch in main) < 2:
        return []
    if main in COMPASS_WORDS:
        return []
    out: list[tuple[str, str]] = []
    for key in dict.fromkeys(k for k in keys if k):
        out.append(("exact", key))
    expansions: list[str] = []
    period_exps: list[str] = []
    # Expand explicit period-marked geographic abbreviations ('I. Ruja' -> 'isola ruja',
    # 'Rif. Bolognola' -> 'rifugio bolognola') without touching bare 'i' or 'rif'.
    for r in raw:
        rs = r.replace("*", "").strip()
        for pat, head_word in _PERIOD_ABBREVS:
            m_pa = pat.match(rs)
            if m_pa:
                rest_k = index.query_keys([m_pa.group(1)])[0][0]
                if len(rest_k) >= 3:
                    exp_pa = f"{head_word} {rest_k}"
                    if exp_pa not in expansions:
                        expansions.append(exp_pa)
                    if exp_pa not in period_exps:
                        period_exps.append(exp_pa)
    for k in dict.fromkeys(k for k in keys if k):
        for exp in _expand_abbrevs(k):
            if exp not in expansions:
                expansions.append(exp)
            for exp2 in _expand_abbrevs(exp):
                if exp2 not in expansions:
                    expansions.append(exp2)
    for exp in expansions:
        out.append(("exact", exp))
    main_exps = list(dict.fromkeys(_expand_abbrevs(main) + [
        e for e in period_exps
        if (e.startswith("isola ") and main.startswith("i "))
        or (e.startswith("rifugio ") and main.startswith("rif "))
    ]))
    toks = _tokens(main_exps[0] if len(main_exps) == 1 else main)
    # Strip trailing compass/directional qualifier ('Sardegna Orientale' -> 'sardegna',
    # 'Liguria Orientale' -> 'liguria') so compass-qualified regions match cleanly without
    # losing to unrelated homonyms as weak `trim` hits.
    if len(toks) >= 2 and toks[-1] in COMPASS_WORDS:
        base = " ".join(toks[:-1])
        if len(base) >= 4 and base not in COMPASS_WORDS and base not in vocab.first:
            out.append(("exact~", base))
    # A bare 1-token generic feature word ('Cala', 'Capo', 'Spiaggia') names no specific place:
    # allow `exact` only (for towns literally named 'Ponte'/'Castello') and skip `core~`,
    # `fuzzy`, and `extend` so it cannot pull random features ('Cala di Luna', 'Capo Ferro').
    if len(toks) == 1 and toks[0] in vocab.first and toks[0] not in features.DEFINITE_ARTICLES:
        return list(dict.fromkeys(out))
    if len(toks) >= 2 and toks[0] in LEADING_ARTICLES and len(" ".join(toks[1:])) >= 4:
        out.append(("exact~", " ".join(toks[1:])))
    elif len(toks) == 1 and len(toks[0]) >= 4:
        for art in ADD_ARTICLES:
            out.append(("exact~", f"{art} {toks[0]}"))
    # Connective 'di'/'del' and regular Italian singular/plural head equivalence
    # ('Isola San Pietro' <-> 'Isola di San Pietro', 'Forche Canapine' <-> 'Forca Canapine',
    # 'Monte Sibillini' <-> 'Monti Sibillini') so morphological head variants match as near-exact.
    for variant_toks in [toks] + [_tokens(e) for e in expansions]:
        if len(variant_toks) >= 2 and vocab._resolve_first(variant_toks[0]) is not None:
            head0 = variant_toks[0]
            rest_str = " ".join(variant_toks[1:])
            for alt_h in features.italian_head_variants(head0):
                if head0 in vocab.first or alt_h in vocab.first:
                    out.append(("exact~", f"{alt_h} {rest_str}"))
            if variant_toks[1] in ("di", "del") and len(variant_toks) >= 3:
                out.append(("exact~", f"{head0} {' '.join(variant_toks[2:])}"))
            elif variant_toks[1] not in vocab.connectives:
                for conn in ("di", "del"):
                    out.append(("exact~", f"{head0} {conn} {rest_str}"))
    eff_main = " ".join(toks)
    core = vocab.core(toks)
    if core and " ".join(core) != eff_main:
        out.append(("core", " ".join(core)))
    out.append(("core~", eff_main))                 # the query against gazetteer cores
    if core and " ".join(core) != eff_main:
        out.append(("core~", " ".join(core)))       # core against core
    # Positional/relational mountain prefixes ('Pie di Vettore' -> 'vettore', 'Croce di Pizzo'
    # -> 'pizzo', 'Pied du Mont ...') probe gazetteer cores so 'Monte Vettore' / 'Monte Pizzo'
    # surface directly when the prefixed compound is absent from gazetteers.
    m_pos = _POS_PREFIX_RE.match(eff_main)
    if m_pos:
        pos_rest = eff_main[m_pos.end():].strip()
        if len(pos_rest) >= 4 and pos_rest not in vocab.first and pos_rest not in COMPASS_WORDS:
            out.append(("core~", pos_rest))
            pos_core = vocab.core(_tokens(pos_rest))
            if pos_core and len(" ".join(pos_core)) >= 4:
                out.append(("core~", " ".join(pos_core)))
    out.append(("fuzzy", eff_main))
    # For hyphenated 2-part spellings (e.g. historical romanizations like 'Shen-fi' for
    # 'Shensi' or 'Hu-peh' for 'Hupeh'), also fuzzy-search the compact spaceless form of
    # both query and raw label text so the hyphen-turned-space does not burn the 1-edit budget.
    for raw_s in (query, text or ""):
        if "-" in raw_s:
            rtoks = _tokens(index.query_keys([raw_s.replace("*", "")])[0][0])
            if len(rtoks) == 2:
                compact_q = "".join(rtoks)
                if len(compact_q) >= 5 and compact_q != eff_main:
                    out.append(("fuzzy", compact_q))
    if eff_main != main:
        out.append(("fuzzy", main))
    # When an interior/leading 'S.' abbreviation produced multiple saint expansions
    # ('Nughedu di S. Niccolò' -> 'nughedu san niccolo'), let fuzzy check the primary
    # san/santa expansions too so 1-letter spelling variants ('Niccolò'/'Nicolò') resolve.
    if len(main_exps) > 1 and len(toks) >= 3:
        for exp in main_exps:
            et = exp.split()
            if any(w in ("san", "santa") for w in et):
                out.append(("fuzzy", exp))
    conn_edge = vocab.connectives | features.ELIDED_CONNECTIVES
    for i in range(1, len(toks)):
        for raw_part in (toks[i:], toks[:-i]):
            # Strip stray leading/trailing connectives ('di nora' -> 'nora', 'promontorio di'
            # -> 'promontorio') so connective phrases trim cleanly in any language even when
            # the leading feature noun is absent from `vocab.first`.
            part = list(raw_part)
            while len(part) > 1 and part[0] in conn_edge:
                part = part[1:]
            while len(part) > 1 and part[-1] in conn_edge:
                part = part[:-1]
            # A trim of connectives only, one feature word or bare compass word alone, names nothing.
            if (part and max(len(t) for t in part) >= 4
                    and not all(t in conn_edge for t in part)
                    and not (len(part) == 1 and (
                        part[0] in vocab.first
                        or part[0] in COMPASS_WORDS
                    ))):
                out.append(("trim", " ".join(part)))
    out.append(("extend", eff_main))
    if core and " ".join(core) != eff_main:
        out.append(("fuzzy-core", " ".join(core)))
    # When the parser proposed a spelling correction (`text != query`), also search the raw
    # label spelling via fuzzy / fuzzy-core (plus feature-head + 'di' insertion when absent)
    # so a slight parser mis-correction or omitted Italian 'di' cannot hide a 1-edit match.
    for fk_toks in [toks] + (
        [_tokens(rk) for rk, _ in index.query_keys([text.replace("*", "")])
         if rk and rk not in (main, eff_main)]
        if (text and text != query) else []
    ):
        fk = " ".join(fk_toks)
        if not fk or (len(fk_toks) == 1 and fk_toks[0] in vocab.first):
            continue
        if fk != eff_main:
            out.append(("fuzzy", fk))
            fk_core = vocab.core(fk_toks)
            if fk_core and " ".join(fk_core) != fk:
                out.append(("fuzzy-core", " ".join(fk_core)))
        if (len(fk_toks) >= 2 and fk_toks[0] in vocab.first
                and fk_toks[0] not in features.DEFINITE_ARTICLES
                and fk_toks[1] not in vocab.connectives):
            out.append(("fuzzy", f"{fk_toks[0]} di {' '.join(fk_toks[1:])}"))
    # Deduplicate on the method too: a core hit must fit the feature word and a trim hit
    # need not, so "massa" as the core of "Castello di Massa" and as its trim differ.
    return list(dict.fromkeys(out))


def _haversine(a: Candidate, b: Candidate) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


_CODE = re.compile(r"^[A-Z]{2,3}$")


#: Max fraction of the core (non-head) name that fuzzy matching may alter.
MAX_CORE_EDIT_RATIO = 0.35
MAX_WIDE_OCR_RATIO = 0.35


def _core_text(key: str, vocab) -> str:
    core = vocab.core(key.split())
    return " ".join(core) if core else key


def _fuzzy_plausible(q_key: str, hit_key: str, vocab, wide: bool = False) -> bool:
    """Reject fuzzy hits that rewrite too much of the actual (non-head) place name
    (e.g. 'monte sento' -> 'monte soko' alters 75% of 'sento').

    Strip feature heads only when BOTH sides carry a recognized head word — if only one side
    strips a head (e.g. singular/plural 'forca canapine' vs 'forche canapine', or a typo in
    the head word 'mago del fusaro' vs 'lago del fusaro'), compare the full strings instead.
    """
    q_core = vocab.core(q_key.split())
    h_core = vocab.core(hit_key.split())
    if q_core and h_core:
        ca, cb = " ".join(q_core), " ".join(h_core)
    else:
        ca, cb = q_key, hit_key
    shorter = min(len(ca), len(cb))
    if shorter == 0:
        return False
    if wide:
        return search.ocr_distance(ca, cb) / shorter <= MAX_WIDE_OCR_RATIO
    return search.damerau_levenshtein(ca, cb) / shorter <= MAX_CORE_EDIT_RATIO


def _fit(fclass: str | None, fcode: str | None, classes: tuple[str, ...],
         codes: tuple[str, ...]) -> int:
    """0 = fits the query's feature word, 1 = no feature word, 2 = contradicts it."""
    if not classes:
        return 1
    if fclass not in classes:
        return 2
    if codes and fcode and fcode not in codes:
        return 2
    return 0


def retrieve(places: list[tuple[str, str]], top: int = TOP,
             hints: Hints | None = None,
             country: str | None = None,
             use_italy: bool | None = None) -> dict[str, list[Candidate]]:
    """`places` is [(query, text)]; returns {query: ranked candidates}.

    `hints` (the label's heading, text and collection; `hints.Hints`) vote weakly for
    countries when no other place of the label does. `country` forces the context to one
    country (the judge's `look_in`). `use_italy` controls the Italy-only OSM/Overture/
    Wikidata layer (default: on when `data/italy.duckdb` exists and `country` is None or
    'IT'; never applied to foreign countries).
    """
    vocab = features.vocabulary()
    plan = {q: views(q, t, vocab) for q, t in places}
    q_toks = {}
    for q, t in places:
        raw_k = index.query_keys([q])[0][0]
        exps = list(_expand_abbrevs(raw_k))
        for raw_s in (q, t or ""):
            rs = raw_s.replace("*", "").strip()
            for pat, head_word in _PERIOD_ABBREVS:
                m_pa = pat.match(rs)
                if m_pa:
                    rest_k = index.query_keys([m_pa.group(1)])[0][0]
                    if len(rest_k) >= 3:
                        cand_e = f"{head_word} {rest_k}"
                        if cand_e not in exps:
                            exps.append(cand_e)
        q_toks[q] = _tokens(exps[0] if len(exps) == 1 else raw_k)
    heads = {q: vocab.head_classes(q_toks[q]) for q, _ in places}
    head_codes = {q: vocab.head_codes(q_toks[q]) for q, _ in places}

    # 1. Name hits per view (GeoNames globally).
    def keys(*ms):
        return [k for vs in plan.values() for m, k in vs if m in ms]

    exact_hits = search.exact(keys("exact", "exact~", "core", "trim"))
    core_hits = search.cores(keys("core~"))
    fuzzy_hits = {k: search.fuzzy(k) for k in dict.fromkeys(keys("fuzzy", "fuzzy-core"))}
    extend_hits = {k: search.extend(k, vocab.connectives) for k in dict.fromkeys(keys("extend"))}
    every = (*exact_hits.values(), *core_hits.values(), *fuzzy_hits.values(),
             *extend_hits.values())
    rows = search.places_for(list({h.key_id for hs in every for h in hs}))

    found: dict[str, dict[int, Candidate]] = {}
    article_only: dict[str, set[int]] = {}
    for q, _ in places:
        best: dict[int, Candidate] = {}
        art_ids: set[int] = set()
        q_words = _tokens(index.query_keys([q])[0][0])
        conn_words = vocab.connectives | features.ELIDED_CONNECTIVES
        n_content = sum(1 for w in q_words if w not in conn_words)
        for view, key in plan[q]:
            method = view.rstrip("~")
            hits = {"fuzzy": fuzzy_hits, "fuzzy-core": fuzzy_hits, "extend": extend_hits}.get(
                method, core_hits if view == "core~" else exact_hits).get(key, [])
            if method == "trim":
                kept_content = sum(1 for w in key.split() if w not in conn_words)
                cost = max(1, n_content - kept_content)
            else:
                cost = None
            for h in hits:
                if method in ("fuzzy", "fuzzy-core") and not _fuzzy_plausible(key, h.key, vocab):
                    continue
                for r in rows.get(h.key_id, []):
                    c = Candidate(r.geonameid, r.name, r.matched, method,
                                  h.edits if cost is None else cost, r.lat, r.lon, r.fclass,
                                  r.fcode, r.cc, r.admin1, r.admin2, r.elevation, r.historic,
                                  ocr_cost=h.ocr_cost if cost is None else 0.0)
                    if method in ("core", "fuzzy-core") and (
                        c.fclass in (*NAME_CLASSES, "S")
                        or (c.fclass == "R" and heads[q] != ("R",))
                    ):
                        continue    # settlements, units, buildings and roads match by full name, not core
                    if method in ("core", "fuzzy-core") and heads[q] == ("S",):
                        continue    # a spot/structure head ('Rifugio X') never matches an unrelated stream/peak by core
                    if method == "extend" and c.fcode in COUNTRY_CODES:
                        continue    # never match a country via nickname extension ('paese' -> 'Bel Paese')
                    c.fit = _fit(c.fclass, c.fcode, heads[q], head_codes[q])
                    if c.fcode in SKIP_COMMERCIAL_FCODES and c.fit != 0:
                        continue    # modern hotels/malls/stadiums never beat natural features or towns
                    if method == "exact":
                        k_toks = _tokens(key)
                        m_toks = _tokens(index.query_keys([r.matched])[0][0])
                        compact_hit = (
                            len(k_toks) != len(m_toks)
                            and "".join(k_toks) == "".join(m_toks)
                        )
                    else:
                        compact_hit = False
                    c.alias = (view == "exact~" or compact_hit
                               or _plain(r.matched) != _plain(r.name))
                    old = best.get(c.geonameid)
                    if old is None or (METHODS.index(method), c.alias, c.ocr_cost or c.edits) < (
                            METHODS.index(old.method), old.alias, old.ocr_cost or old.edits):
                        best[c.geonameid] = c
                        if view == "exact~":
                            art_ids.add(c.geonameid)
                        else:
                            art_ids.discard(c.geonameid)
        found[q] = best
        article_only[q] = art_ids

    # 1b. Supplementary Italy-only lookup (OSM + Overture + Wikidata) and polygon extents.
    #     Skipped when `use_italy=False` or when the user's dataset focus explicitly excludes IT.
    focus_allows_it = (
        hints is None or hints.focus is None or "IT" in hints.focus
    )
    ital_con = (
        italy.shared()
        if use_italy is not False and focus_allows_it and (country is None or country == "IT")
        else None
    )
    if ital_con is not None:
        _merge_italy(found, plan, heads, head_codes, places, vocab, ital_con, article_only)

    # Drop article-added/stripped variants when the literal name already matches a country
    # or ADM1 region ('Toscana' is the region, never a beach named 'La Toscana'). Also
    # suppress tiny namesake hamlets/parks in *other* regions ('Sardegna' PPL in Varese,
    # 'Corsica' PPL in Florence/Milan) unless another exact place on the label names that
    # hamlet's own region or province (e.g. 'Varese, Sardegna').
    for q, _ in places:
        region_hits = [
            c for c in found[q].values()
            if c.method == "exact" and c.geonameid not in article_only[q]
            and c.fcode in (*COUNTRY_CODES, "ADM1", "ADM1H")
        ]
        if region_hits:
            for gid in list(article_only[q]):
                found[q].pop(gid, None)
            article_only[q].clear()
            region_keys = {(c.cc, c.admin1) for c in region_hits}
            region_ccs = {c.cc for c in region_hits if c.fcode in COUNTRY_CODES}
            other_admin1 = {
                (c.cc, c.admin1) for oq, _ in places if oq != q
                for c in found[oq].values()
                if c.method == "exact" and c.geonameid not in article_only[oq]
                and c.fcode in ("ADM1", "ADM2", "ADM1H", "ADM2H", "PPLA", "PPLA2")
                and c.cc and c.admin1
            }
            for gid, c in list(found[q].items()):
                if (c.fcode in ("PPL", "PPLX", "PPLL", "LCTY")
                        or c.method in ("core", "fuzzy-core")):
                    same_region = ((c.cc, c.admin1) in region_keys
                                   or c.cc in region_ccs
                                   or (c.cc, c.admin1) in other_admin1)
                    if not same_region:
                        found[q].pop(gid, None)

    # 2. Each place's votes and coarse readings; a place is ranked by the others' alone.
    codes = {q for q, t in places if _CODE.match((t or q).strip("()*. "))}
    code_units = search.admin2_units(
        [(t or q).strip("()*. ") for q, t in places if q in codes])
    votes: dict[str, dict[str, float]] = {}
    own: dict[str, dict[str, float]] = {}
    coarse: dict[str, list[Candidate]] = {}
    microstates = _microstate_ccs()
    for q, t in places:
        per_cc: dict[str, float] = {}
        units: list[Candidate] = []
        letters = sum(ch.isalpha() for ch in q)
        if letters >= MIN_VOTE_LETTERS:
            for c in found[q].values():
                # Supplementary Italy rows and article-variant hits never cast country votes.
                if c.source != "geonames" or c.geonameid in article_only[q]:
                    continue
                is_micro_terr = (
                    c.cc in microstates
                    and c.fcode in ("PCLIX", "PCLD", "PCLS", "TERR", "PCL")
                )
                is_micro_unit = c.cc in microstates and c.fcode in UNIT_CODES
                named_country = c.fcode in COUNTRY_CODES and not is_micro_terr
                named_unit = named_country or (c.fcode in UNIT_CODES and not is_micro_unit)
                broad_unit = named_country or (c.fcode in ("ADM1", "ADM1H") and not is_micro_unit)
                if not c.cc or not (c.method == "exact" or (c.method == "trim" and broad_unit)):
                    continue
                w = (3.0 if named_country
                     else 2.0 if (c.fcode in ("ADM1", "ADM1H") and not is_micro_unit)
                     else 2.0 if (c.fcode in ("ADM2", "ADM2H") and not is_micro_unit and not c.alias)
                     else 1.0)
                per_cc[c.cc] = max(per_cc.get(c.cc, 0), w)
                if named_unit:
                    units.append(c)
            # A fine name found exactly in several countries is weaker evidence for each
            # ("Gréa": a village in Cameroon and one in Chad). Countries and units keep
            # their weight: they name where the label is.
            fine = [cc for cc, w in per_cc.items() if w == 1.0]
            for cc in fine:
                per_cc[cc] = 1.0 / len(fine)
        # Short 2-3 letter codes ('MS', 'TN', 'SA') vote only via admin2_units, never via
        # stray GeoNames 2-letter PCLI aliases ('SA' -> United States). When a code exists in
        # multiple countries (e.g. 'SA' = Salerno IT & Salamanca ES), prefer countries backed by
        # hints or other exact places on the label so Spanish Salamanca cannot hijack Italian
        # labels like 'Iglesias (SA)'.
        if q in codes:
            code_str = (t or q).strip("()*. ")
            matched_u = [u for u in code_units if u.admin2 == code_str]
            matched_ccs = {u.cc for u in matched_u if u.cc}
            if len(matched_ccs) > 1:
                hint_ccs = set(hints.strong()) | set(hints.weak()) if hints else set()
                preferred = matched_ccs & hint_ccs
                if not preferred:
                    other_exact_ccs = {
                        c.cc for oq, _ in places if oq != q
                        for c in found[oq].values()
                        if c.cc and c.method == "exact" and c.geonameid not in article_only[oq]
                    }
                    preferred = matched_ccs & other_exact_ccs
                if preferred:
                    matched_u = [u for u in matched_u if u.cc in preferred]
            # If another place on the label is an unambiguous single-province or single-region
            # exact feature in the same country (e.g. 'Cabras', 'Putzu Idu', 'Badde Salighes',
            # 'Porto Torres' only exist as municipalities in Sardinia IT/14), drop any 2-letter
            # code unit whose region or province contradicts it (prevents historic '(SA)' =
            # Sardegna from being hijacked by Provincia di Salerno).
            _muni_codes = ("PPLC", "PPLA", "PPLA2", "PPLA3", "ADM3")
            uniq_provinces: dict[str, set[tuple[str, str]]] = defaultdict(set)
            uniq_regions: dict[str, set[str]] = defaultdict(set)
            place_prov_spread: dict[tuple[str, str], int] = {}
            for oq, otext in places:
                if oq == q:
                    continue
                # A doubtful/garbled transcription ('Gaugi*' -> Gangi in PA) must not
                # contradict an explicit 2-letter province code on the label.
                if "*" in (otext or "") or "!" in (otext or ""):
                    continue
                by_cc_prov: dict[str, set[tuple[str, str]]] = defaultdict(set)
                by_cc_reg: dict[str, set[str]] = defaultdict(set)
                muni_cc_reg: dict[str, set[str]] = defaultdict(set)
                muni_cc_prov: dict[str, set[tuple[str, str]]] = defaultdict(set)
                for c in found[oq].values():
                    if (c.method == "exact" and c.geonameid not in article_only[oq]
                            and c.fclass in ("P", "A", "T", "H", "L", "V") and c.cc and c.admin1):
                        if c.fcode in _muni_codes:
                            muni_cc_reg[c.cc].add(c.admin1)
                            if c.admin2:
                                muni_cc_prov[c.cc].add((c.admin1, c.admin2))
                        if c.fclass != "A":
                            by_cc_reg[c.cc].add(c.admin1)
                            if c.admin2:
                                by_cc_prov[c.cc].add((c.admin1, c.admin2))
                for cc_k, provs in by_cc_prov.items():
                    place_prov_spread[(oq, cc_k)] = len(provs)
                    if 1 <= len(provs) <= 2:
                        uniq_provinces[cc_k] |= provs
                for cc_k, regs in by_cc_reg.items():
                    if len(regs) == 1:
                        uniq_regions[cc_k] |= regs
                # A unique municipality ('Porto Torres' PPLA3/ADM3 in IT/14/SS) establishes
                # regional identity even if an urban quarter (PPLX) shares the name elsewhere.
                for cc_k, regs in muni_cc_reg.items():
                    if len(regs) == 1:
                        uniq_regions[cc_k] |= regs
                for cc_k, provs in muni_cc_prov.items():
                    if len(provs) == 1:
                        uniq_provinces[cc_k] |= provs

            def _code_corroborated(
                u, _q: str = q, _spread: dict = place_prov_spread,
            ) -> bool:
                # A hyper-generic place appearing in >= 4 provinces of the country ('Torre',
                # 'Ponte', 'San Pietro') cannot override a unique municipality contradicting `u`.
                return any(
                    _spread.get((oq, u.cc), 1) < 4
                    and c.method == "exact" and c.geonameid not in article_only[oq]
                    and c.cc == u.cc and c.admin1 == u.admin1 and c.admin2 == u.admin2
                    for oq, _ in places if oq != _q
                    for c in found[oq].values()
                )

            pre_filter_ccs = {u.cc for u in matched_u if u.cc}
            contradicted_ccs = {
                u.cc for u in matched_u
                if not _code_corroborated(u) and (
                    (u.cc in uniq_provinces and u.admin1 and u.admin2
                     and (u.admin1, u.admin2) not in uniq_provinces[u.cc])
                    or (u.cc in uniq_regions and u.admin1
                        and u.admin1 not in uniq_regions[u.cc])
                )
            }
            if contradicted_ccs:
                # If a 2-letter code ('SA') contradicted a unique municipality/region in a
                # candidate country ('Porto Torres' in IT/14 vs 'Salerno' IT/04), drop ALL
                # province-code interpretations so it cannot fall back onto a third country
                # ('Salamanca' ES) via a generic noun ('Torre').
                matched_u = [u for u in matched_u if _code_corroborated(u) and u.cc in contradicted_ccs]
            else:
                matched_u = [
                    u for u in matched_u
                    if _code_corroborated(u) or (
                        not (u.cc in uniq_provinces and u.admin1 and u.admin2
                             and (u.admin1, u.admin2) not in uniq_provinces[u.cc])
                        and not (u.cc in uniq_regions and u.admin1
                                 and u.admin1 not in uniq_regions[u.cc])
                    )
                ]
            # A 2-3 letter code ('SA', 'MS', 'TN') resolves strictly to its filtered ADM2
            # `matched_u` units — never a stray village ('Sa' in Cameroon) or an unfiltered
            # Italy OSM ADM2 row ('Salerno' with admin2=None) that bypassed contradiction checks.
            # If a contradicting province was dropped (e.g. historic '(SA)' = Sardegna beside
            # 'Cabras'), still keep its country vote for any country corroborated by another
            # exact place on the label so 'Cabras (SA)' stays in Italy rather than Guinea-Bissau.
            found[q] = {}
            code_w = 1.0 if len(matched_ccs) > 1 else 2.0
            for u in matched_u:
                per_cc[u.cc] = max(per_cc.get(u.cc, 0), code_w)
                units.append(Candidate(u.geonameid, u.name, u.matched, "exact", 0, u.lat,
                                       u.lon, u.fclass, u.fcode, u.cc, u.admin1, u.admin2,
                                       u.elevation, False))
                # A code names its unit: the unit is the code's own exact reading.
                found[q].setdefault(u.geonameid, units[-1])
            if not matched_u and pre_filter_ccs:
                for cc_keep in pre_filter_ccs:
                    if cc_keep in uniq_regions or cc_keep in uniq_provinces:
                        per_cc[cc_keep] = max(per_cc.get(cc_keep, 0), 1.0)
        votes[q], coarse[q] = per_cc, units
        # What the place may say about its own context: only that it names a country or
        # a first-level unit ("Peru.", "Trentino."), never that a village somewhere
        # shares its name ("Bakou" in Chad, "Varena" as a Lithuanian district).
        own[q] = {c.cc: (3.0 if c.fcode in COUNTRY_CODES else 2.0) for c in units
                  if c.method == "exact" and (c.fcode in COUNTRY_CODES
                                              or c.fcode in ("ADM1", "ADM1H"))}
    strong = hints.strong() if hints else {}
    cover_a1 = hints.cover_admin1() if hints else set()
    emp_a1 = set(hints.empirical_regions) if (hints and hints.empirical_regions) else set()
    if country:
        strong = {country: 100.0}
        cover_a1 = set()
        emp_a1 = set()
    weak = hints.weak() if hints else {}
    if emp_a1:
        # Soft country tie-break toward empirical prior countries when no strong hint conflicts.
        for ecc, _ in emp_a1:
            weak[ecc] = max(weak.get(ecc, 0.0), 0.75)
    contexts = {}
    for q, _ in places:
        others = [p for p, _ in places if p != q]
        extra: dict[str, float] = dict(strong)
        if own[q]:
            # An exact Country or ADM1 unit ('Peru.', 'Sardegna', 'Trentino.') always speaks
            # for its own country context, even when another fine/garbled token on the label
            # happens to match an unrelated hamlet abroad ('Paroli' in India, 'Goino' in RU).
            for cc, w in own[q].items():
                extra[cc] = extra.get(cc, 0.0) + w
        ctx_q = _context(others, votes, coarse, extra)
        if cover_a1:
            for cc_a1 in cover_a1:
                if cc_a1[0] in ctx_q.countries:
                    ctx_q.admin1.add(cc_a1)
        elif emp_a1 and not ctx_q.admin1 and not ctx_q.admin2:
            # Apply soft empirical regional prior ONLY when the label itself named no admin1/admin2
            # and either has no country context or agrees with the prior country.
            emp_ccs = {cc for cc, _ in emp_a1}
            if not ctx_q.countries:
                ctx_q.countries = set(emp_ccs)
            if ctx_q.countries & emp_ccs:
                for cc_a1 in emp_a1:
                    if cc_a1[0] in ctx_q.countries:
                        ctx_q.admin1.add(cc_a1)
        contexts[q] = ctx_q

    # A place the label's countries do not hold exactly gets one more edit inside them
    # ("Derm" beside Cirenaica: Derna, two edits, beats Daraj, one edit, by nearness).
    for q, _ in places:
        # Never run fuzzy-wide on a bare 1-token generic feature head word ('Cala', 'Capo').
        if (len(q_toks[q]) == 1 and q_toks[q][0] in vocab.first
                and q_toks[q][0] not in features.DEFINITE_ARTICLES):
            continue
        ctx = contexts[q]
        # Unless the label's countries already hold the name exactly (or by its core).
        if not ctx.countries or any(ctx.level(c) <= 2 and TIER[c.method] == 0
                                    for c in found[q].values()):
            continue
        key = index.query_keys([q])[0][0]
        # Brute force inside a country needs no chunk filter: the plain budget plus one.
        extra_hits = search.fuzzy_in(key, search.plain_budget(len(key)) + 1, ctx.countries)
        extra_rows = search.places_for([h.key_id for h in extra_hits])
        for h in extra_hits:
            if not _fuzzy_plausible(key, h.key, vocab, wide=True):
                continue
            for r in extra_rows.get(h.key_id, []):
                if r.cc in ctx.countries and r.geonameid not in found[q]:
                    c = Candidate(r.geonameid, r.name, r.matched, "fuzzy-wide", h.edits, r.lat,
                                  r.lon, r.fclass, r.fcode, r.cc, r.admin1, r.admin2,
                                  r.elevation, r.historic, ocr_cost=h.ocr_cost)
                    c.alias = _plain(r.matched) != _plain(r.name)
                    found[q][r.geonameid] = c

    # 3. Rank: context, method, nearness; then again with the other places' leaders.
    ranked: dict[str, list[Candidate]] = {}
    favoured = {cc for cc, w in weak.items() if w == max(weak.values())} if weak else set()
    for q in found:
        for c in found[q].values():
            c.context = contexts[q].level(c)
            c.hinted = 0 if c.cc in favoured else 1
        ranked[q] = sorted(found[q].values(), key=lambda c: c.rank_key)
    # Mutual close-pair discovery across multi-place labels: when two places have many
    # global homonyms (e.g. 'Pula' in 10+ countries + 'Promontorio di Nora' trimmed to 'Nora'),
    # ranking only against each place's arbitrary #1 `geonameid` misses the unique pair sitting
    # right next to each other (<= NEAR_KM[0] = 15 km in the same country). Boost genuine
    # non-fuzzy local pairs so they surface into the top shortlist before pass-1 anchoring.
    if len(ranked) >= 2:
        _pair_methods = ("exact", "core", "trim")
        fine_by_q = {
            q: [
                c for c in cs[:80]
                if c.method in _pair_methods and c.cc
                and c.fcode not in COUNTRY_CODES and c.fcode not in UNIT_CODES
            ]
            for q, cs in ranked.items()
        }
        q_list = list(fine_by_q)
        for i_q in range(len(q_list)):
            q1 = q_list[i_q]
            c1s = fine_by_q[q1]
            if not c1s:
                continue
            by_cc1: dict[str, list[Candidate]] = defaultdict(list)
            for c in c1s:
                by_cc1[c.cc].append(c)
            for j_q in range(i_q + 1, len(q_list)):
                q2 = q_list[j_q]
                for c2 in fine_by_q[q2]:
                    for c1 in by_cc1.get(c2.cc, ()):
                        if abs(c1.lat - c2.lat) > 0.25 or abs(c1.lon - c2.lon) > 0.35:
                            continue
                        d = _haversine(c1, c2)
                        if d <= NEAR_KM[0]:
                            if c1.km is None or d < c1.km:
                                c1.km = d
                            if c2.km is None or d < c2.km:
                                c2.km = d
        for cs in ranked.values():
            cs.sort(key=lambda c: c.rank_key)

    # Two passes. First only places found strongly (tier 0 or 1) anchor distances, so two
    # weak guesses cannot vouch for each other; then the first pass's leaders anchor.
    base = {q: [c.context for c in cs] for q, cs in ranked.items()}
    anchors = {q: cs[0] for q, cs in ranked.items()
               if cs and TIER[cs[0].method] <= 1}
    for _ in range(2):
        for q, cs in ranked.items():
            for c, ctx0 in zip(cs, base[q], strict=True):
                c.context = ctx0
            others = [c for oq, c in anchors.items() if oq != q]
            # Coarse country / ADM1 / ADM2 centroids (e.g. center of Sardinia or La Spezia)
            # constrain via context containment, never by pulling coastal places inland.
            local_others = [o for o in others if o.fcode not in COUNTRY_CODES
                            and o.fcode not in UNIT_CODES]
            for c in cs:
                d_anc = min((_haversine(c, o) for o in local_others), default=None)
                if d_anc is not None:
                    c.km = d_anc if (c.km is None or c.km > NEAR_KM[0]) else min(c.km, d_anc)
                if others and _contains(c, others):
                    c.context, c.km = 0, 0.0
                elif c.admin1 is None and c.fclass in ("T", "H", "L", "V") \
                        and c.km is not None and c.km <= BESIDE_KM and c.context >= 2:
                    # Natural features without admin codes inherit nearby context: province
                    # level only when genuinely close (<= 15 km), region level otherwise, so
                    # a stream 35 km away cannot outrank a neighbouring provincial capital.
                    if local_others:
                        beside = min(local_others, key=lambda o: _haversine(c, o))
                        promoted = beside.context if c.km <= NEAR_KM[0] else max(1, beside.context)
                        c.context = min(c.context, promoted)
            cs.sort(key=lambda c: c.rank_key)
        # Only exact/core leaders anchor distances in pass 2: a weak fuzzy-core or trim hit
        # (e.g. 'Passo delle Oche' in Bergamo for 'Punta delle Oche') must not pull another
        # place across the country.
        anchors = {q: cs[0] for q, cs in ranked.items()
                   if cs and cs[0].method in ("exact", "core")}
    for q, cs in ranked.items():
        kept = [c for c in cs if not (c.method == "fuzzy-wide" and c.km is not None
                                      and c.km > WIDE_KM)]
        ranked[q] = _seat(kept, top)
    # Enrich non-IT (and any un-enriched IT) GeoNames candidates with global Overture
    # polygon bounding boxes so worldwide localities carry honest polygon-based uncertainty.
    if extents.available():
        need_gids = [
            c.geonameid for cs in ranked.values() for c in cs
            if c.geonameid > 0 and c.extent_km is None
        ]
        if need_gids:
            g_ext = extents.geonames_extents(need_gids)
            for cs in ranked.values():
                for c in cs:
                    if c.geonameid > 0 and c.extent_km is None and c.geonameid in g_ext:
                        c.extent_km, c.bbox, _, c.extent_source = g_ext[c.geonameid]
    return ranked


NAME_CLASSES = ("P", "A")
ITALY_DEDUP_KM = 3.0


def _merge_italy(found: dict[str, dict[int, Candidate]], plan: dict, heads: dict,
                 head_codes: dict, places: list[tuple[str, str]], vocab, ital_con,
                 article_only: dict[str, set[int]] | None = None) -> None:
    """Add Italy OSM/Overture/Wikidata candidates and attach real Italy polygon extents."""
    def keys(*ms):
        return [k for vs in plan.values() for m, k in vs if m in ms]

    exact_hits = search.exact(keys("exact", "exact~", "core", "trim"), con=ital_con)
    core_hits = search.cores(keys("core~"), con=ital_con)
    fuzzy_hits = {
        k: search.fuzzy(k, con=ital_con) for k in dict.fromkeys(keys("fuzzy", "fuzzy-core"))
    }
    extend_hits = {
        k: search.extend(k, vocab.connectives, con=ital_con)
        for k in dict.fromkeys(keys("extend"))
    }
    every = (*exact_hits.values(), *core_hits.values(), *fuzzy_hits.values(),
             *extend_hits.values())
    rows = italy.places_for(list({h.key_id for hs in every for h in hs}), con=ital_con)

    # Enrich GeoNames IT rows directly from pre-matched polygon extents first.
    it_gids = [c.geonameid for cs in found.values() for c in cs.values()
               if c.cc == "IT" and c.geonameid > 0]
    gn_ext = italy.geonames_extents(it_gids, con=ital_con)
    for cs in found.values():
        for c in cs.values():
            if c.cc == "IT" and c.geonameid in gn_ext:
                c.extent_km, c.bbox, _, c.extent_source = gn_ext[c.geonameid]

    for q, _ in places:
        gn_it = [c for c in found[q].values() if c.cc == "IT" and c.source == "geonames"]
        extra: dict[int, Candidate] = {}
        q_words = _tokens(index.query_keys([q])[0][0])
        conn_words = vocab.connectives | features.ELIDED_CONNECTIVES
        n_content = sum(1 for w in q_words if w not in conn_words)
        for view, key in plan[q]:
            method = view.rstrip("~")
            hits = {"fuzzy": fuzzy_hits, "fuzzy-core": fuzzy_hits, "extend": extend_hits}.get(
                method, core_hits if view == "core~" else exact_hits).get(key, [])
            if method == "trim":
                kept_content = sum(1 for w in key.split() if w not in conn_words)
                cost = max(1, n_content - kept_content)
            else:
                cost = None
            for h in hits:
                if method in ("fuzzy", "fuzzy-core") and not _fuzzy_plausible(key, h.key, vocab):
                    continue
                for row in rows.get(h.key_id, []):
                    (pid, src, src_id, name, matched, _lang, historic, lat, lon, fclass, fcode,
                     cc, admin1, admin2, elev, ext_km, y0, x0, y1, x1) = row
                    if method in ("core", "fuzzy-core") and fclass in (*NAME_CLASSES, "S"):
                        continue
                    if method in ("core", "fuzzy-core") and heads[q] == ("S",):
                        continue
                    if method == "extend" and fcode in COUNTRY_CODES:
                        continue
                    bbox = (y0, x0, y1, x1) if y0 is not None else None
                    c = Candidate(pid, name, matched, method,
                                  h.edits if cost is None else cost, lat, lon, fclass, fcode,
                                  cc, admin1, admin2, elev, historic, source=src,
                                  source_id=src_id, extent_km=ext_km, bbox=bbox,
                                  extent_source=src_id if ext_km is not None else "",
                                  ocr_cost=h.ocr_cost if cost is None else 0.0)
                    c.fit = _fit(c.fclass, c.fcode, heads[q], head_codes[q])
                    if method == "exact":
                        k_toks = _tokens(key)
                        m_toks = _tokens(index.query_keys([matched])[0][0])
                        compact_hit = (
                            len(k_toks) != len(m_toks)
                            and "".join(k_toks) == "".join(m_toks)
                        )
                    else:
                        compact_hit = False
                    c.alias = (view == "exact~" or compact_hit
                               or _plain(matched) != _plain(name))
                    old = extra.get(pid)
                    if old is None or (METHODS.index(method), c.alias, c.ocr_cost or c.edits) < (
                            METHODS.index(old.method), old.alias, old.ocr_cost or old.edits):
                        extra[pid] = c
                        if article_only is not None:
                            if view == "exact~":
                                article_only[q].add(pid)
                            else:
                                article_only[q].discard(pid)

        # Deduplicate against existing GeoNames IT candidates: enrich polygon extent instead
        # of adding a duplicate row; genuinely missing Italian places enter `found[q]`.
        for pid, c in extra.items():
            # GeoNames already holds every Italian ADM1/ADM2 (and geonames_extents already
            # enriched their polygons); do not duplicate them as separate candidates.
            if c.fcode in UNIT_CODES and any(g.fcode in UNIT_CODES for g in gn_it):
                continue
            p_name, p_match = _plain(c.name), _plain(c.matched)
            dup = next((g for g in gn_it if g.fclass == c.fclass
                        and _haversine(g, c) <= ITALY_DEDUP_KM
                        and (_plain(g.name) in (p_name, p_match)
                             or _plain(g.matched) in (p_name, p_match))), None)
            if dup is not None:
                if c.extent_km is not None and (dup.extent_km is None
                                                or c.extent_km > dup.extent_km):
                    dup.extent_km, dup.bbox, dup.extent_source = (
                        c.extent_km, c.bbox, c.source_id)
                continue
            found[q][pid] = c


#: Countries whose entire settlement spread (5–95% diagonal) is under this threshold are
#: micro-states whose GeoNames `ADM1` divisions are village/parish-sized (~2–10 km).
#: Their `ADM1` rows vote like fine settlements (weight 1.0) rather than full regions (2.0),
#: preventing micro-state parish homonyms from hijacking a larger neighbor's country context.
MICROSTATE_MAX_KM = 35.0


@lru_cache(maxsize=1)
def _microstate_ccs() -> frozenset[str]:
    rows = index.shared().execute(
        "select cc, quantile_cont(lat, 0.05), quantile_cont(lat, 0.95), "
        "       quantile_cont(lon, 0.05), quantile_cont(lon, 0.95) "
        "from places where fclass = 'P' and cc is not null group by cc"
    ).fetchall()
    out: set[str] = set()
    for cc, la0, la1, lo0, lo1 in rows:
        if la0 is None or lo0 is None:
            continue
        p1, p2 = math.radians(la0), math.radians(la1)
        h = (math.sin((p2 - p1) / 2) ** 2
             + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo1 - lo0) / 2) ** 2)
        if 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h))) < MICROSTATE_MAX_KM:
            out.add(cc)
    return frozenset(out)


@lru_cache(maxsize=65536)
def _plain(name: str) -> str:
    from georef.parsing.ground import fold

    return "".join(ch for ch in fold(name) if ch.isalnum())


def _context(others: list[str], votes: dict, coarse: dict,
             extra: dict[str, float] | None = None) -> Context:
    ctx = Context()
    total: dict[str, float] = defaultdict(float)
    for q in others:
        for cc, w in votes[q].items():
            total[cc] += w
    for cc, w in (extra or {}).items():
        total[cc] += w
    if not total:
        return ctx
    best = max(total.values())
    ctx.countries = {cc for cc, v in total.items() if v == best}
    ctx.votes = dict(total)
    for q in others:
        for c in coarse[q]:
            if c.cc not in ctx.countries:
                continue
            if c.fcode in ("ADM1", "ADM1H"):
                ctx.admin1.add((c.cc, c.admin1))
            elif c.fcode in ("ADM2", "ADM2H"):
                ctx.admin2.add((c.cc, c.admin1, c.admin2))
    return ctx


def _contains(c: Candidate, others: list[Candidate]) -> bool:
    """A country or unit holding one of the label's other places."""
    if c.fcode in COUNTRY_CODES:
        return any(o.cc == c.cc for o in others)
    if c.fcode in ("ADM1", "ADM1H"):
        return any((o.cc, o.admin1) == (c.cc, c.admin1) and o.fcode not in ("ADM1", "ADM1H")
                   for o in others)
    if c.fcode in ("ADM2", "ADM2H"):
        return any((o.cc, o.admin1, o.admin2) == (c.cc, c.admin1, c.admin2)
                   and o.fcode not in ("ADM2", "ADM2H") for o in others)
    return False


def _seat(ranked: list[Candidate], top: int) -> list[Candidate]:
    """The top candidates, keeping seats for what must not be crowded out.

    Protected: the exact country or first-level-unit readings of the name ("la Grecia"
    on a Turkish label is Greece, outside the context) and the best SEATS of every
    method. They displace the lowest-ranked unprotected candidates, never each other.
    Also caps fragmented identical-name OSM park/reserve sub-polygons to 2 seats so one
    multi-polygon park cannot flood the shortlist.
    """
    deduped: list[Candidate] = []
    park_seen: dict[tuple, int] = defaultdict(int)
    for c in ranked:
        if c.fcode in PARK_FCODES:
            pkey = (_plain(c.name), c.cc, c.admin1, c.fcode)
            if park_seen[pkey] >= 2:
                continue
            park_seen[pkey] += 1
        deduped.append(c)
    ranked = deduped
    named = [c for c in ranked if c.method == "exact"
             and (c.fcode in COUNTRY_CODES or c.fcode in ("ADM1", "ADM1H"))][:SEATS]
    # Keep 1 seat for the top exact candidate of up to 4 additional countries so many
    # domestic homonyms cannot crowd out an exact cross-border/foreign namesake.
    exact_other_ccs: list[Candidate] = []
    seen_ccs: set[str] = {ranked[0].cc} if (ranked and ranked[0].cc) else set()
    for c in ranked:
        if c.method == "exact" and c.cc and c.cc not in seen_ccs:
            exact_other_ccs.append(c)
            seen_ccs.add(c.cc)
            if len(exact_other_ccs) >= 4:
                break
    protected: list[Candidate] = []
    for c in (named + exact_other_ccs
              + [c for m in METHODS for c in [x for x in ranked if x.method == m][:SEATS]]):
        if c not in protected:
            protected.append(c)
    chosen = list(ranked[:top])
    for c in protected:
        if c in chosen:
            continue
        for i in range(len(chosen) - 1, -1, -1):
            if chosen[i] not in protected:
                chosen[i] = c
                break
    return sorted(chosen, key=lambda c: c.rank_key)
