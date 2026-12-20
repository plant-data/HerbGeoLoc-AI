"""Choose one reading per place of a label, scored together, with "none" a real option.

Every place of the label offers its top candidates (block 2) and **none**. A combination
takes one option per place and is scored as a whole:

  match       how the name was found: exact, without its feature word, a spelling within
              the edit budget, words trimmed or added (`MATCH`), less per extra edit
  context     inside a unit the label names, in the label's country, outside it
              (`CONTEXT`, from block 2's context level); a spelling outside the label's
              country costs twice, which puts it below "none" ("L. di Garda" is not
              Garra in Pakistan)
  kind        the feature word fits the candidate's class, or contradicts it (`FIT`)
  prominence  structural feature tier (municipalities/settlements/named landforms beat
              bare unlinked `LCTY`/`PPLX` micro-toponyms on ties, without big-city bias)
  rank        block 2's own order, as a small tie-breaker (`RANK_STEP` per position)
  coherence   per place, the mean agreement with the other chosen places: a unit holds
              the place (by admin codes) or a fine place lies within reach of the other
              (25 km plus half of each one's size; the nearer, the more it agrees); far
              apart or in another unit costs

"none" scores `NONE` and has no coherence: a place is left unmatched when every reading
of it scores less, which is what a name in no gazetteer gets ("M. Serramarzo": its only
readings are a hill 655 km away and one in Angola). No population, no prominence.

The best combination is the answer's raw material; the runner-up is the best one that
puts the collecting site elsewhere (more than `ELSEWHERE_KM` away). A small margin between
the two is a close call (`Choice.close`), which `locate` hands to the judge.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from georef.candidates.retrieve import Candidate
from georef.locate.extent import contains, gap_km, is_unit, km_between, size_km

WEAK = ("fuzzy", "fuzzy-core", "fuzzy-wide", "trim", "extend")
FUZZY = ("fuzzy", "fuzzy-core", "fuzzy-wide")

MATCH = {"exact": 1.0, "core": 0.9, "fuzzy": 0.8, "trim": 0.55, "extend": 0.45,
         "fuzzy-core": 0.55, "fuzzy-wide": 0.55}
EDIT_COST = 0.06           # per word beyond the first (trim / extend)
OCR_BASE = 0.35            # a single visually confusable OCR substitution costs nothing extra
OCR_STEP = 0.12            # penalty per OCR-weighted edit unit above OCR_BASE
CONTEXT = {0: 0.25, 1: 0.2, 2: 0.1, 3: 0.0, 4: -0.4}
FIT = {0: 0.1, 1: 0.0, 2: -0.3}
ALIAS_PENALTY = 0.02            # primary name beats alias / article variant on ties
EXACT_UNIT_BONUS = 0.05         # an explicitly named ADM1/ADM2 beats lone wrong-province villages
UNREQUESTED_PARK_PENALTY = 0.02   # settlements/landforms beat parks when no park word asked
UNREQUESTED_BEACH_PENALTY = 0.06  # bare island/town names ('Tavolara') beat namesake beaches
UNREQUESTED_SPOT_PENALTY = 0.08   # settlements/landforms beat buildings/churches (S) on ties
UNREQUESTED_OSM_LCTY_PENALTY = 0.08  # bare OSM locality points lose to municipalities/landforms
UNREQUESTED_LCTY_PENALTY = 0.04      # other unrequested LCTY/PPLX micro-toponyms lose on ties
PROMINENCE_MUNI_BONUS = 0.025     # municipalities / admin seats (PPLC..PPLA3, ADM3; no city bias)
PROMINENCE_FEATURE_BONUS = 0.015  # settlements (PPL/PPLA4) and named landforms/water features
PROMINENCE_BACKING_BONUS = 0.010  # Wikidata/Overture/polygon backing on named features (capped)
COVER_ADMIN1_BONUS = 0.25         # right curator folder ADM1 beats mild fuzzy/fit mismatch
COVER_ADMIN1_PENALTY = 0.20       # wrong ADM1 when curator folder specifies an ADM1
RANK_STEP = 0.005
NONE = 0.4
LOCAL_KM = 25.0
AGREE, DISAGREE = 0.2, -0.8
MAX_COMBINATIONS = 20000
MAX_OPTIONS = 8
ELSEWHERE_KM = 10.0
CLOSE_MARGIN = 0.05


@dataclass
class Combination:
    chosen: list[Candidate | None]       # one per place, in the label's order
    score: float
    parts: list[float] = field(default_factory=list)   # each place's share of the score

    def site(self) -> Candidate | None:
        """The finest chosen place: the smallest, a unit only when nothing else is."""
        picks = [c for c in self.chosen if c is not None]
        if not picks:
            return None
        from georef.locate.geometry import finest

        return finest(picks)


@dataclass
class Choice:
    best: Combination | None
    runner_up: Combination | None
    ranked: list[Combination]            # distinct sites, best first
    options: list[list[Candidate]]       # what each place offered
    top_combos: list[Combination] = field(default_factory=list)   # top sorted combos for geometry

    @property
    def margin(self) -> float | None:
        if self.best is None or self.runner_up is None:
            return None
        return self.best.score - self.runner_up.score

    @property
    def close(self) -> bool:
        return self.margin is not None and self.margin < CLOSE_MARGIN


def edit_penalty(c: Candidate) -> float:
    """OCR-weighted penalty for fuzzy matches; word-count penalty for trim/extend."""
    if c.method in FUZZY:
        cost = c.ocr_cost if c.ocr_cost > 0 else float(c.edits)
        return OCR_STEP * max(0.0, cost - OCR_BASE)
    if c.method in ("trim", "extend"):
        return EDIT_COST * max(0, c.edits - 1)
    return 0.0


#: Incorporated municipalities / admin seats (every rural commune PPLA3/ADM3 receives the
#: exact same structural tier as major cities PPLC/PPLA — zero big-city bias).
_PROMINENT_MUNI_FCODES = frozenset({"PPLC", "PPLA", "PPLA2", "PPLA3", "ADM3"})
#: Established settlements and named physical landforms / water features.
_PROMINENT_FEATURE_FCODES = frozenset({
    "PPL", "PPLA4", "PASS", "MT", "PK", "PKS", "MTS", "VLC", "HLL", "HLLS",
    "VAL", "VALS", "ISL", "ISLS", "LK", "LKS", "STM", "GLCR", "CAPE", "PEN",
    "GULF", "BAY", "SPNG", "RDGE", "CRTR",
})


def _cand_admin1(c: Candidate, cover_ccs: set[str]) -> str | None:
    a1 = c.admin1
    if a1 is None and c.cc and c.cc in cover_ccs:
        from georef.candidates.judge import candidate_admin

        a1 = candidate_admin(c)[0]
    if a1 in (None, "", "00"):
        return None
    return a1


def _cover_bonus_eligible(c: Candidate) -> bool:
    """In-region bonus applies to exact/core names, mild 1-edit fuzzy variants, or 1-word extends
    (never heavy 2-edit fuzzy collisions or truncated trim stubs)."""
    if c.method in ("exact", "core"):
        return True
    if c.method == "fuzzy":
        cost = c.ocr_cost if c.ocr_cost > 0 else float(c.edits)
        return c.edits <= 1 and cost <= 1.2
    if c.method == "extend":
        return c.edits <= 1
    return False


def unary(
    c: Candidate,
    rank: int,
    elevation_m: float | None,
    cover_admin1: set[tuple[str, str]] | None = None,
) -> float:
    s = MATCH[c.method] - edit_penalty(c)
    s += CONTEXT.get(c.context, 0.0) + FIT.get(c.fit, 0.0) - RANK_STEP * rank
    if cover_admin1 and c.cc and not is_unit(c):
        cov_ccs = {cc for cc, _ in cover_admin1}
        a1 = _cand_admin1(c, cov_ccs)
        if a1 is not None:
            if (c.cc, a1) in cover_admin1:
                if _cover_bonus_eligible(c):
                    s += COVER_ADMIN1_BONUS
            elif c.cc in cov_ccs:
                s -= COVER_ADMIN1_PENALTY
    if c.alias and not (is_unit(c) and c.method == "exact"):
        s -= ALIAS_PENALTY
    if (c.method == "exact" and c.fcode in ("ADM1", "ADM1H", "ADM2", "ADM2H")
            and c.context <= 2):
        s += EXACT_UNIT_BONUS
    if c.fit == 1 and c.fcode in ("PRK", "RESN", "RESF"):
        s -= UNREQUESTED_PARK_PENALTY
    if c.fcode == "BCH" and (c.fit == 1 or c.method == "core"):
        s -= UNREQUESTED_BEACH_PENALTY
    if c.fit == 1 and c.fclass == "S":
        s -= UNREQUESTED_SPOT_PENALTY
    if c.fit == 1 and (c.fcode == "PPLX" or (
            c.fcode == "LCTY" and c.source == "osm" and c.extent_km is None
            and not c.source_id.startswith("osm:relation"))):
        s -= UNREQUESTED_OSM_LCTY_PENALTY if c.fcode == "LCTY" else UNREQUESTED_LCTY_PENALTY
    if c.method in ("exact", "core"):
        if c.fcode in _PROMINENT_MUNI_FCODES:
            s += PROMINENCE_MUNI_BONUS
        elif (c.fcode in _PROMINENT_FEATURE_FCODES
              and not (c.fclass == "H" and c.fit == 1 and c.method == "core")):
            bonus = PROMINENCE_FEATURE_BONUS
            if c.source in ("wikidata", "overture") or c.extent_km is not None:
                bonus += PROMINENCE_BACKING_BONUS
            s += min(PROMINENCE_MUNI_BONUS, bonus)
    if c.context == 4 and c.method in WEAK:
        s += CONTEXT[4]         # a spelling outside the label's country: below "none"
    del elevation_m             # elevation checks intentionally disabled; kept for signature compat
    return s


def pair(a: Candidate, b: Candidate) -> float:
    """How well two chosen readings agree: +AGREE together, down to DISAGREE far apart."""
    if is_unit(a) and is_unit(b):
        h1, h2 = contains(a, b), contains(b, a)
        if h1 is True or h2 is True:
            return AGREE
        if h1 is False or h2 is False:
            return DISAGREE
    for unit, other in ((a, b), (b, a)):
        if is_unit(unit):
            held = contains(unit, other)
            if held is None and is_unit(other):
                held = contains(other, unit)
            if held is True:
                return AGREE
            if held is False:
                return DISAGREE
            d = km_between(unit.lat, unit.lon, other.lat, other.lon)
            return AGREE / 2 if d <= size_km(unit) / 2 + LOCAL_KM else DISAGREE / 2
    # When a place carries a real Italy bbox, `gap_km` already measures from its box edge;
    # point-only places add at most 10 km so a 48 km gap from an MTS/STM is still a clear
    # disagreement rather than near-zero. For Italy municipalities with a real polygon bbox,
    # `gap_km` is already outside the municipal border, so reach tightens to 12 km (matching
    # `_split_limit`): sites inside the commune stay at +AGREE, while sites 8+ km outside
    # lose corroboration cleanly.
    muni_bbox = any(
        x.cc == "IT" and x.bbox is not None and x.fcode in ("PPLA3", "PPLA4", "ADM3", "ADM4")
        for x in (a, b)
    )
    pad_a = 0.0 if (a.cc == "IT" and a.bbox is not None) else min(10.0, size_km(a) / 2)
    pad_b = 0.0 if (b.cc == "IT" and b.bbox is not None) else min(10.0, size_km(b) / 2)
    reach = (12.0 if muni_bbox else LOCAL_KM) + pad_a + pad_b
    d = gap_km(a, b)
    if d <= reach:                  # nearer agrees more, falling smoothly to 0 at `reach`
        return AGREE * (1 - d / reach)
    return max(DISAGREE, DISAGREE * (d - reach) / reach)


def without_twins(cands: list[Candidate]) -> list[Candidate]:
    """One reading per place on the ground: a municipality (A) and its own town (P) share
    a name and a point ("Villa Santina" ADM3 and PPLA3); the town stands for both. Spot
    features (S: train stations, hotels) are never collapsed onto a city."""
    out: list[Candidate] = []
    for c in cands:
        twin = next((o for o in out if o.name == c.name and not is_unit(o) and not is_unit(c)
                     and {o.fclass, c.fclass} == {"P", "A"}
                     and km_between(o.lat, o.lon, c.lat, c.lon) <= ELSEWHERE_KM), None)
        if twin is None:
            out.append(c)
        elif c.fclass == "P":
            out[out.index(twin)] = c
    return out


def _options_per_place(n_options: list[int]) -> list[int]:
    """Cut each place's options until the product of (options + none) fits the budget."""
    k = [min(n, MAX_OPTIONS) for n in n_options]
    while math.prod(x + 1 for x in k) > MAX_COMBINATIONS:
        i = max(range(len(k)), key=lambda j: k[j])
        k[i] -= 1
    return k


def choose(candidates: list[list[Candidate]], elevation_m: float | None = None,
           fixed: dict[int, Candidate | None] | None = None,
           span_pairs: set[tuple[int, int]] | None = None,
           cover_admin1: set[tuple[str, str]] | None = None) -> Choice:
    """`candidates[i]` are place i's ranked readings; `fixed` pins a place's option.
    `span_pairs` lists `(i, j)` index pairs connected by an explicit two-endpoint relation
    (`between`, `from_to`, `along`) so legitimate spans are not treated as spatial conflicts.
    `cover_admin1` optionally provides curator-folder `(cc, admin1)` regions so candidates inside
    the folder's ADM1 outrank mild fuzzy or feature-class mismatches outside it."""
    fixed = fixed or {}
    span_set = span_pairs or set()
    cov_a1 = cover_admin1 or None
    candidates = [without_twins(cs) for cs in candidates]
    ks = _options_per_place([len(cs) for cs in candidates])
    options: list[list[Candidate | None]] = []
    for i, (cs, k) in enumerate(zip(candidates, ks, strict=True)):
        options.append([fixed[i]] if i in fixed else [*cs[:k], None])
    n_places = len(options)
    scores = [
        {id(c): unary(c, r, elevation_m, cov_a1) for r, c in enumerate(cs)}
        for cs in candidates
    ]

    # Precompute dense index-addressed unary scores, unit flags, and pairwise coherence so the
    # inner product loop avoids millions of `id()`, `is_unit()`, and dict lookups.
    u_tbl: list[list[float]] = []
    unit_tbl: list[list[bool]] = []
    for i, opts in enumerate(options):
        us: list[float] = []
        units: list[bool] = []
        sc_i = scores[i]
        for c in opts:
            if c is None:
                us.append(NONE)
                units.append(False)
            else:
                u = sc_i.get(id(c))
                if u is None:                   # a pinned reading from a fresh search
                    u = unary(c, 0, elevation_m, cov_a1)
                us.append(u)
                units.append(is_unit(c))
        u_tbl.append(us)
        unit_tbl.append(units)

    # pair_tbl[i][j][oi][oj] = pair(options[i][oi], options[j][oj]) for non-None options
    pair_tbl: list[list[list[list[float]]]] = [
        [[] for _ in range(n_places)] for _ in range(n_places)
    ]
    for i in range(n_places):
        opts_i = options[i]
        for j in range(i + 1, n_places):
            opts_j = options[j]
            mat_ij: list[list[float]] = []
            mat_ji: list[list[float]] = [[0.0] * len(opts_i) for _ in range(len(opts_j))]
            for oi, a in enumerate(opts_i):
                row_ij = [0.0] * len(opts_j)
                if a is not None:
                    for oj, b in enumerate(opts_j):
                        if b is not None:
                            val = pair(a, b)
                            row_ij[oj] = val
                            mat_ji[oj][oi] = val
                mat_ij.append(row_ij)
            pair_tbl[i][j] = mat_ij
            pair_tbl[j][i] = mat_ji

    non_span_others: list[list[int]] = [
        [j for j in range(n_places) if j != i and (min(i, j), max(i, j)) not in span_set]
        for i in range(n_places)
    ]
    all_others: list[list[int]] = [
        [j for j in range(n_places) if j != i] for i in range(n_places)
    ]

    combos: list[Combination] = []
    idx_ranges = [range(len(opts)) for opts in options]
    for idxs in itertools.product(*idx_ranges):
        parts = [0.0] * n_places
        total = 0.0
        for i in range(n_places):
            oi = idxs[i]
            c = options[i][oi]
            if c is None:
                parts[i] = NONE
                total += NONE
                continue
            u = u_tbl[i][oi]
            p_i = pair_tbl[i]
            # Coarse admin units (ADM1/PCLI) must not dilute a sharp fine-to-fine spatial
            # contradiction (e.g. a namesake 116 km from the named municipality inside the
            # same region). Explicit between/from_to/along endpoint pairs are exempted.
            coherence = 0.0
            if not unit_tbl[i][oi]:
                fine_sum = 0.0
                fine_n = 0
                fine_min = 1.0
                for j in non_span_others[i]:
                    oj = idxs[j]
                    if options[j][oj] is not None and not unit_tbl[j][oj]:
                        v = p_i[j][oi][oj]
                        fine_sum += v
                        fine_n += 1
                        if v < fine_min:
                            fine_min = v
                if fine_n and fine_min <= -0.5:
                    coherence = fine_sum / fine_n
                else:
                    all_sum = 0.0
                    all_n = 0
                    for j in all_others[i]:
                        oj = idxs[j]
                        if options[j][oj] is not None:
                            all_sum += p_i[j][oi][oj]
                            all_n += 1
                    if all_n:
                        coherence = all_sum / all_n
            else:
                all_sum = 0.0
                all_n = 0
                for j in all_others[i]:
                    oj = idxs[j]
                    if options[j][oj] is not None:
                        all_sum += p_i[j][oi][oj]
                        all_n += 1
                if all_n:
                    coherence = all_sum / all_n
            sc = u + coherence
            parts[i] = sc
            total += sc
        combos.append(Combination([options[i][idxs[i]] for i in range(n_places)], total, parts))
    combos.sort(key=lambda x: -round(x.score, 9))
    ranked: list[Combination] = []
    for combo in combos:
        site = combo.site()
        if all(not _same_site(site, r.site()) for r in ranked):
            ranked.append(combo)
        if len(ranked) >= 6:
            break
    best = ranked[0] if ranked else None
    runner = ranked[1] if len(ranked) > 1 else None
    top_combos = [c for c in combos if any(x is not None for x in c.chosen)][:40]
    # Also preserve top spatially coherent combinations (all chosen fine places within
    # LOCAL_KM of each other) so a local extend/fuzzy match right next to a named landmark
    # is never crowded out of the judge shortlist by distant exact homonyms.
    if top_combos and not _spatially_coherent(top_combos[0]):
        seen = {id(c) for c in top_combos}
        added = 0
        for c in combos:
            if id(c) in seen or not any(x is not None for x in c.chosen):
                continue
            if _spatially_coherent(c):
                top_combos.append(c)
                seen.add(id(c))
                added += 1
                if added >= 15:
                    break
    return Choice(best, runner, ranked, [list(cs) for cs in candidates], top_combos)


def _spatially_coherent(combo: Combination) -> bool:
    """True when every pair of chosen non-unit places lies within LOCAL_KM of each other."""
    fine = [c for c in combo.chosen if c is not None and not is_unit(c)]
    for i, a in enumerate(fine):
        for b in fine[i + 1:]:
            if gap_km(a, b) > LOCAL_KM:
                return False
    return True


def _same_site(a: Candidate | None, b: Candidate | None) -> bool:
    if a is None or b is None:
        return a is b
    return km_between(a.lat, a.lon, b.lat, b.lon) <= ELSEWHERE_KM
