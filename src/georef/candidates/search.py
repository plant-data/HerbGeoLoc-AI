"""Name lookups against the index: exact on a key, and fuzzy within an edit budget.

Fuzzy search is exact in what it promises. Every key is cut into padded 3-letter chunks,
`len + 2` of them; one edit changes at most 3 chunks and one transposition at most 4. So a
key within `k` Damerau-Levenshtein edits of the query shares at least `len + 2 - 4k` of
the query's chunks (the count filter). The search counts, per key, the query chunks it
holds, keeps the keys at or above that count, and checks the edit distance on those
alone. No candidate within the budget is missed, and no first-letter rule is needed: a
garbled first letter ("Mago del Diavolo") costs one edit like any other.
"""

from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass

from georef.candidates.index import is_shared_con, shared

_CACHE_MAX = 32768
_CACHE_LOCK = threading.Lock()
_FUZZY_CACHE: OrderedDict[tuple[str, str, int], tuple[Hit, ...]] = OrderedDict()
_EXTEND_CACHE: OrderedDict[tuple[str, str, frozenset[str]], tuple[Hit, ...]] = OrderedDict()


def _db_tag(con) -> str | None:
    if is_shared_con(con):
        return "gn"
    italy_mod = sys.modules.get("georef.candidates.italy")
    if italy_mod is not None and italy_mod.is_shared_con(con):
        return "it"
    return None


def _cache_get(cache: OrderedDict, key):
    with _CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _cache_put(cache: OrderedDict, key, val) -> None:
    with _CACHE_LOCK:
        cache[key] = val
        cache.move_to_end(key)
        if len(cache) > _CACHE_MAX:
            cache.popitem(last=False)


def clear_cache() -> None:
    with _CACHE_LOCK:
        _FUZZY_CACHE.clear()
        _EXTEND_CACHE.clear()

#: Visually / OCR-confusable character pairs (19th-century print & handwriting).
_OCR_PAIRS = {
    frozenset(p) for p in (
        "gs", "ce", "eo", "co", "ao", "ae", "il", "ij", "it", "lt",
        "nu", "uv", "nm", "nr", "rt", "ft", "fs", "bh", "bd", "pb", "do",
        "gq", "gz", "sz", "kh", "vy",
    )
}
_OCR_PAIRS_2 = frozenset(
    a + b for p in _OCR_PAIRS for a, b in (tuple(p), tuple(p)[::-1])
)
#: Multi-character OCR stroke-split / ligature confusions (2 chars <-> 1 char).
_OCR_LIGATURES = {
    ("rn", "m"), ("nn", "m"), ("in", "m"), ("ni", "m"),
    ("cl", "d"), ("vv", "w"), ("ii", "u"), ("li", "h"),
    ("ri", "n"), ("th", "t"), ("ph", "f"),
}
_VOWELS = frozenset("aeiou")
OCR_SUB_COST = 0.35
OCR_FINAL_VOWEL_COST = 0.85   # Italian word-final vowel flips often name another village
OCR_LIG_COST = 0.40
OCR_DOUBLE_COST = 0.40
OCR_SWAP_COST = 0.50


def _word_end(s: str, idx: int) -> bool:
    return idx == len(s) - 1 or s[idx + 1] == " "


def damerau_levenshtein(a: str, b: str) -> int:
    """Unweighted Damerau-Levenshtein edit distance between two folded strings."""
    if a == b:
        return 0
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i >= 2 and j >= 2 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[m][n]


def ocr_distance(a: str, b: str, max_cost: float | None = None) -> float:
    """OCR-weighted edit distance between two folded keys.

    Visually confusable letters (`g/s`, `n/u`, `i/l`, `c/e`, `f/t`), ligature splits
    (`rn/m`, `cl/d`, `th/t`), and doubled-letter slips cost less than unrelated edits;
    word-final vowel flips (`Campello` vs `Campelli`) stay expensive because Italian
    toponyms often differ only in their ending vowel.

    When `max_cost` is provided, aborts early once no alignment can finish at or below
    `max_cost`, returning `max_cost + 1.0`.
    """
    if a == b:
        return 0.0
    m, n = len(a), len(b)
    if max_cost is not None and abs(m - n) * OCR_DOUBLE_COST > max_cost + 1e-9:
        return max_cost + 1.0

    pairs_2 = _OCR_PAIRS_2
    ligs = _OCR_LIGATURES
    vowels = _VOWELS
    b_end = [j == n - 1 or b[j + 1] == " " for j in range(n)]
    b_is_v = [ch in vowels for ch in b]
    b_dup = [j >= 1 and b[j] == b[j - 1] for j in range(n)]

    prev2: list[float] | None = None
    prev = [0.0] * (n + 1)
    for j in range(1, n + 1):
        prev[j] = prev[j - 1] + (OCR_DOUBLE_COST if b_dup[j - 1] else 1.0)
    prev_min = 0.0
    cap = (max_cost + 1e-9) if max_cost is not None else None

    for i in range(1, m + 1):
        ca = a[i - 1]
        a_end_i = (i == m) or (a[i] == " ")
        a_v_i = ca in vowels
        del_c = OCR_DOUBLE_COST if i >= 2 and ca == a[i - 2] else 1.0
        a2 = a[i - 2:i] if i >= 2 else ""
        cur = [0.0] * (n + 1)
        cur[0] = prev[0] + del_c
        row_min = cur[0]
        for j in range(1, n + 1):
            cb = b[j - 1]
            if ca == cb:
                sub = 0.0
            elif a_v_i and b_is_v[j - 1] and a_end_i and b_end[j - 1]:
                sub = OCR_FINAL_VOWEL_COST
            elif (ca + cb) in pairs_2:
                sub = OCR_SUB_COST
            else:
                sub = 1.0
            ins_c = OCR_DOUBLE_COST if b_dup[j - 1] else 1.0
            best = prev[j - 1] + sub
            v1 = prev[j] + del_c
            if v1 < best:
                best = v1
            v2 = cur[j - 1] + ins_c
            if v2 < best:
                best = v2
            if prev2 is not None:
                if j >= 2 and ca == b[j - 2] and a[i - 2] == cb:
                    v3 = prev2[j - 2] + OCR_SWAP_COST
                    if v3 < best:
                        best = v3
                if (a2, cb) in ligs:
                    v4 = prev2[j - 1] + OCR_LIG_COST
                    if v4 < best:
                        best = v4
            if j >= 2 and (b[j - 2:j], ca) in ligs:
                v5 = prev[j - 2] + OCR_LIG_COST
                if v5 < best:
                    best = v5
            cur[j] = best
            if best < row_min:
                row_min = best
        if cap is not None and prev_min > cap and row_min > cap:
            return max_cost + 1.0  # type: ignore[operator]
        prev2 = prev
        prev = cur
        prev_min = row_min
    return round(prev[n], 2)


def _strings(values) -> str:
    """A SQL literal list: constants let DuckDB skip sorted blocks by their min/max."""
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def _ints(values) -> str:
    return ", ".join(str(int(v)) for v in values)


def plain_budget(length: int) -> int:
    """The edits a name of this length may differ by, before the chunk filter's limit."""
    return 1 if length <= 8 else 2 if length <= 14 else 3


def edit_budget(length: int) -> int:
    """Edits allowed for a key of this length: 1 up to 8 letters, 2 up to 14, then 3.

    The count filter keeps keys sharing `length + 2 - 4k` chunks; the budget keeps that at
    three or more, or the filter passes millions of keys (a 7-letter word with 2 edits
    would need to share one chunk).
    """
    k = plain_budget(length)
    while k > 0 and length + 2 - 4 * k < 3:
        k -= 1
    return k


def grams(key: str) -> list[str]:
    padded = f"##{key}##"
    return [padded[i:i + 3] for i in range(len(padded) - 2)]


@dataclass(frozen=True)
class Hit:
    key_id: int
    key: str
    edits: int
    ocr_cost: float = 0.0


def exact(keys: list[str], con=None) -> dict[str, list[Hit]]:
    """For each key, the index keys equal to it, or equal to it with spaces removed.

    Spaceless lookup skips keys containing a 1-letter token (e.g. 'v aso' from 'V. Aso',
    'm rosa' from 'M. Rosa') so an abbreviated head letter is never glued onto the name
    ('v aso' -> 'vaso').
    """
    con = con or shared()
    keys = sorted({k for k in keys if k})
    if not keys:
        return {}
    ck_keys = [k for k in keys if all(len(t) >= 2 for t in k.split())]
    if ck_keys:
        compact = [k.replace(" ", "") for k in ck_keys]
        rows = con.execute(
            "select q.k, x.key_id, x.key from (select unnest(?) k) q join keys x on x.key = q.k "
            "union select q.k, x.key_id, x.key from (select unnest(?) k, unnest(?) c) q "
            "join ckeys c on c.ckey = q.c join keys x on x.key_id = c.key_id",
            [keys, ck_keys, compact]).fetchall()
    else:
        rows = con.execute(
            "select q.k, x.key_id, x.key from (select unnest(?) k) q join keys x on x.key = q.k",
            [keys]).fetchall()
    out: dict[str, list[Hit]] = {}
    for k, key_id, key in rows:
        out.setdefault(k, []).append(Hit(key_id, key, 0))
    return out


def fuzzy(key: str, budget: int | None = None, con=None) -> list[Hit]:
    """Index keys within `budget` Damerau-Levenshtein edits of `key` (exact keys excluded)."""
    k = edit_budget(len(key)) if budget is None else budget
    if k <= 0 or not key:
        return []
    tag = _db_tag(con)
    if tag is not None:
        cached = _cache_get(_FUZZY_CACHE, (tag, key, k))
        if cached is not None:
            return list(cached)
    con = con or shared()
    qgrams = grams(key)
    # Chunks are counted as a multiset on the query side, once per key on the index side:
    # a key holding a repeated chunk once still loses at most 4 per edit.
    need = len(qgrams) - 4 * k
    distinct = sorted(set(qgrams))
    if need < 1:
        return []
    min_dist = need - (len(qgrams) - len(distinct))
    # Two queries with JOIN unnest(?): DuckDB uses hash-probe zonemap pushdown (5-11x faster
    # than literal IN lists) and avoids evaluating damerau_levenshtein on mismatched lengths.
    ids = [r[0] for r in con.execute(
        "select g.key_id from grams g join (select unnest(?) as gram) q on g.gram = q.gram "
        "group by g.key_id having count(distinct g.gram) >= ?",
        [distinct, min_dist],
    ).fetchall()]
    if not ids:
        if tag is not None:
            _cache_put(_FUZZY_CACHE, (tag, key, k), ())
        return []
    rows = con.execute(
        "select k.key_id, k.key, k.len, damerau_levenshtein(k.key, ?) "
        "from keys k join (select unnest(?) as id) q on k.key_id = q.id "
        "where k.len between ? and ?",
        [key, ids, len(key) - k, len(key) + k],
    ).fetchall()
    hits = [Hit(key_id, kk, d, ocr_distance(key, kk)) for key_id, kk, n, d in rows
            if abs(n - len(key)) <= k and 1 <= d <= k]
    if tag is not None:
        _cache_put(_FUZZY_CACHE, (tag, key, k), tuple(hits))
    return hits


@dataclass(frozen=True)
class Row:
    """One place reached through one of its names."""

    geonameid: int
    name: str            # the place's main GeoNames name
    matched: str         # the name of the place that matched the query
    lang: str | None
    historic: bool
    lat: float
    lon: float
    fclass: str | None
    fcode: str | None
    cc: str | None
    admin1: str | None
    admin2: str | None
    elevation: int | None


def places_for(key_ids: list[int], con=None) -> dict[int, list[Row]]:
    """Every place holding one of these keys, grouped by key id."""
    con = con or shared()
    if not key_ids:
        return {}
    uniq_kids = sorted(set(key_ids))
    named = con.execute(
        "select n.key_id, n.geonameid, n.name, n.lang, n.historic "
        "from names n join (select unnest(?) as id) q on n.key_id = q.id",
        [uniq_kids],
    ).fetchall()
    if not named:
        return {}
    ids = sorted({r[1] for r in named})
    place = {
        r[0]: r for r in con.execute(
            "select p.geonameid, p.name, p.lat, p.lon, p.fclass, p.fcode, "
            "p.cc, p.admin1, p.admin2, p.elevation "
            "from places p join (select unnest(?) as id) q on p.geonameid = q.id",
            [ids],
        ).fetchall()
    }
    rows = []
    for key_id, gid, matched, lang, historic in named:
        p = place.get(gid)
        if p:
            rows.append((key_id, gid, p[1], matched, lang, historic, *p[2:]))
    out: dict[int, list[Row]] = {}
    for key_id, *rest in rows:
        out.setdefault(key_id, []).append(Row(*rest))
    return out


def admin2_units(codes: list[str], con=None) -> list[Row]:
    """Second-level units whose code is one of `codes` (Italy's "(MS)", "(TN)")."""
    con = con or shared()
    if not codes:
        return []
    rows = con.execute("""
        select geonameid, name, admin2, null, false, lat, lon, fclass, fcode, cc, admin1,
               admin2, elevation from places
        where fcode = 'ADM2' and admin2 in (select unnest(?))""", [codes]).fetchall()
    return [Row(*r) for r in rows]


def cores(keys: list[str], con=None) -> dict[str, list[Hit]]:
    """For each key, the gazetteer keys whose core (feature word stripped) equals it."""
    con = con or shared()
    keys = sorted({k for k in keys if k})
    if not keys:
        return {}
    rows = con.execute(
        "select c.core, k.key_id, k.key from cores c "
        "join (select unnest(?) as core) q on c.core = q.core "
        "join keys k using (key_id)",
        [keys],
    ).fetchall()
    out: dict[str, list[Hit]] = {}
    for core, key_id, key in rows:
        out.setdefault(core, []).append(Hit(key_id, key, 0))
    return out


#: A word index lookup that returns more keys than this says too little to be a candidate
#: set ("valle", "campo"): it is skipped rather than truncated.
MAX_EXTEND = 5000


def extend(key: str, skip: frozenset[str] = frozenset(), con=None) -> list[Hit]:
    """Gazetteer keys holding every word of `key` (3+ letters, not in `skip`), longer than it.

    The cost of a hit (its `edits`) is the number of words it adds.
    """
    words = sorted({w for w in key.split() if len(w) >= 3 and w not in skip})
    if not words:
        return []
    tag = _db_tag(con)
    cache_key = (tag, key, frozenset(words)) if tag is not None else None
    if cache_key is not None:
        cached = _cache_get(_EXTEND_CACHE, cache_key)
        if cached is not None:
            return list(cached)
    con = con or shared()
    ids = [r[0] for r in con.execute(
        "select w.key_id from words w join (select unnest(?) as word) q on w.word = q.word "
        "group by w.key_id having count(distinct w.word) = ? limit ?",
        [words, len(words), MAX_EXTEND + 1],
    ).fetchall()]
    if not ids or len(ids) > MAX_EXTEND:
        if cache_key is not None:
            _cache_put(_EXTEND_CACHE, cache_key, ())
        return []
    n = len(key.split())
    rows = con.execute(
        "select k.key_id, k.key from keys k join (select unnest(?) as id) q on k.key_id = q.id",
        [ids],
    ).fetchall()
    hits = [Hit(key_id, k, len(k.split()) - n) for key_id, k in rows
            if k != key and 0 < len(k.split()) - n <= 3]
    if cache_key is not None:
        _cache_put(_EXTEND_CACHE, cache_key, tuple(hits))
    return hits


def fuzzy_in(key: str, budget: int, countries: set[str], con=None) -> list[Hit]:
    """Keys of places in `countries` within `budget` edits: brute force on a small slice.

    The fallback for a place the label's own countries do not hold under the normal
    budget ("Derm" beside Cirenaica: Derna is two edits away, over a four-letter
    budget of one). One more edit is affordable when the search is confined to a country.
    """
    con = con or shared()
    if budget <= 0 or not countries or not key:
        return []
    rows = con.execute(f"""
        with ids as (select distinct n.key_id from names n join places p using (geonameid)
                     where p.cc in ({_strings(sorted(countries))}))
        select k.key_id, k.key, damerau_levenshtein(k.key, ?) as d
        from keys k join ids using (key_id)
        where k.len between {len(key) - budget} and {len(key) + budget}""", [key]).fetchall()
    return [Hit(key_id, k, d, ocr_distance(key, k)) for key_id, k, d in rows
            if 1 <= d <= budget]
