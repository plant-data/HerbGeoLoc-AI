"""Feature words learned from GeoNames itself: no hand-written vocabulary.

A feature word ("monte", "val", "torrente", "lake", "river") is a word that names a kind
of place. GeoNames says which: among its multi-word main names, the names that start (or
end) with "monte" are mostly class T (mountains, hills), the ones that start with
"torrente" class H (streams). A word is a head word when it starts or ends enough names
and those names are mostly of one class that is neither a settlement (P) nor an
administrative unit (A): "san" and "castel" start names of towns, which are part of the
name rather than a word for its kind. A word is a head word when at least half the names
it starts are features, so "monte" (mountains, and some villages named after them) is one.

A connective ("di", "del", "de", "of") is a short word that follows many different head
words, rarely starts a name ("San" follows many heads too, but starts far more names) and
almost never ends one ("Creek" follows "Lake" in "Lake Creek", and ends thousands).

The tables are learned once at index build (`learn`) and stored in the index.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import duckdb

#: Learning thresholds. Counted over GeoNames main names of two or more words.
MIN_NAMES = 50           # a head word starts (or ends) at least this many names
MIN_SHARE = 0.5          # and at least this share of them are features (not P or A)
FIT_SHARE = 0.15         # a feature class with this share counts as a fit for the word
CODE_FIT_SHARE = 0.05    # a feature code within those classes with this share counts as a fit
MIN_HEADS = 15           # a connective follows at least this many distinct head words
MAX_START_RATIO = 0.2    # and starts names at most this often relative to following heads
MAX_END_RATIO = 0.05     # and ends names at most this often: a connective never comes last
NAME_CLASSES = ("P", "A")

#: GeoNames/OSM sub-codes naming the same physical kind (singular/plural/diminutive).
CODE_SIBLINGS = (
    frozenset({"ISL", "ISLET", "ISLS"}),
    frozenset({"MT", "PK", "MTS", "PKS", "HLL", "HLLS"}),
    frozenset({"VAL", "VALS"}),
    frozenset({"LK", "LKS", "LKI", "RSV"}),
    frozenset({"STM", "STMI", "STMS"}),
    frozenset({"CAPE", "PT"}),
    frozenset({"GULF", "BAY", "COVE"}),
)


def _expand_siblings(codes: list[str]) -> tuple[str, ...]:
    out = set(codes)
    for group in CODE_SIBLINGS:
        if out & group:
            out |= group
    return tuple(sorted(out))


def learn(con: duckdb.DuckDBPyConnection) -> None:
    """Write `heads(word, position, classes, n)` and `connectives(word, n)` into the index."""
    con.execute("""create or replace temp table toks as
        select n.key_id, p.fclass, string_split(n.key, ' ') as t
        from names n join places p using (geonameid)
        where n.source = 'name' and p.fclass is not null and n.key like '% %'""")
    con.execute(f"""create or replace table heads as
        with pos as (
            select t[1] as word, 'first' as position, fclass from toks
            union all select t[len(t)], 'last', fclass from toks),
        counts as (select word, position, fclass, count(*) as c from pos
                   where length(word) >= 2 and not regexp_matches(word, '^[0-9]+$')
                   group by all),
        totals as (select word, position, sum(c) as n,
                          sum(c) filter (where fclass not in {NAME_CLASSES}) as features
                   from counts group by all)
        select t.word, t.position, t.n,
               list(c.fclass order by c.c desc) filter (
                   where c.c >= {FIT_SHARE} * t.n and c.fclass not in {NAME_CLASSES}) as classes
        from totals t join counts c using (word, position)
        where t.n >= {MIN_NAMES} and coalesce(t.features, 0) >= {MIN_SHARE} * t.n
        group by t.word, t.position, t.n""")
    con.execute(f"""create or replace table connectives as
        with after as (
            select t[2] as word, t[1] as head from toks
            where len(t) >= 3 and t[1] in (select word from heads where position = 'first')),
        follows as (select word, count(*) as n, count(distinct head) as heads from after
                    where length(word) <= 5 group by word),
        starts as (select t[1] as word, count(*) as s from toks group by 1),
        ends as (select t[len(t)] as word, count(*) as e from toks group by 1)
        select f.word, f.n from follows f left join starts s using (word)
          left join ends e using (word)
        where f.heads >= {MIN_HEADS} and not regexp_matches(f.word, '[0-9]')
          and coalesce(s.s, 0) <= {MAX_START_RATIO} * f.n
          and coalesce(e.e, 0) <= {MAX_END_RATIO} * f.n""")


def _code_kinds(codes: tuple[str, ...]) -> int:
    """Number of distinct feature kinds in `codes`, collapsing `CODE_SIBLINGS` groups."""
    rem = set(codes)
    n = 0
    for group in CODE_SIBLINGS:
        if rem & group:
            n += 1
            rem -= group
    return n + len(rem)


def _coherent_trailing(classes: tuple[str, ...], codes: tuple[str, ...]) -> bool:
    """Keep trailing head words that name a coherent feature kind ('lake', 'mountain',
    'church', 'berg', 'pass'), dropping saints' names, adjectives and compass words
    ('marco', 'pietro', 'maria', 'bellavista', 'vecchio', 'nord') whose GeoNames rows are
    a grab-bag of unrelated churches, hotels, squares, farms and streams."""
    if not codes:
        return len(classes) == 1
    kinds = _code_kinds(codes)
    if classes and classes[0] == "S":
        return classes == ("S",) and kinds <= 2
    return kinds <= 2 or (classes == ("T", "H") and kinds <= 3)


#: Elided Italian prepositions/articles produced when apostrophes fold to spaces ("dell'Asinara").
ELIDED_CONNECTIVES = frozenset({"dell", "all", "dall", "nell", "sull", "d", "l"})
#: Definite articles (Italian + Sardinian + English) and bare compass words that never name
#: a geographic feature kind even when frequent at the start of GeoNames names.
DEFINITE_ARTICLES = frozenset({"la", "il", "lo", "le", "gli", "li", "l", "sa", "su", "the"})
_COMPASS_NON_HEADS = frozenset({
    "north", "south", "east", "west", "nord", "sud", "est", "ovest", "central", "centrale",
})
#: Commercial/spot-only GeoNames codes whose leading words are brand/chain/modifier noise
#: ('Holiday Inn', 'Best Western', 'North School', 'Hampton Inn'), not geographic head nouns.
_NOISY_SPOT_CODES = frozenset({
    "HTL", "BLDG", "SCH", "MALL", "PO", "REST", "CMP", "CMTY", "CH", "OFFC", "PRKG",
})
#: Purely commercial POI codes that must never mint a leading feature head on their own
#: (e.g. 'gran' from 'Gran Hotel ...' falsely turning 'Gran Sasso' into a hotel query).
_COMMERCIAL_HEAD_CODES = frozenset({
    "HTL", "REST", "MALL", "PRKG", "OFFC", "BLDG", "AIRP", "STDM",
})
#: Schema version of the cached `head_codes.json` sidecar file.
_CACHE_VERSION = 6


def italian_head_variants(word: str) -> tuple[str, ...]:
    """Regular Italian singular <-> plural inflections for a leading geographic head word
    (e.g. 'forche' <-> 'forca', 'rocche' <-> 'rocca', 'laghi' <-> 'lago', 'monti' <-> 'monte',
    'valichi' <-> 'valico', 'passi' <-> 'passo'). Pure regular morphology, no wordlists."""
    if len(word) < 4 or not word.isalpha():
        return ()
    out: list[str] = []
    if word.endswith("che") and len(word) >= 5:
        out.append(word[:-3] + "ca")
    elif word.endswith("ca"):
        out.append(word[:-2] + "che")
    elif word.endswith("ghe") and len(word) >= 5:
        out.append(word[:-3] + "ga")
    elif word.endswith("ga"):
        out.append(word[:-2] + "ghe")
    elif word.endswith("chi") and len(word) >= 5:
        out.append(word[:-3] + "co")
    elif word.endswith("co"):
        out.append(word[:-2] + "chi")
    elif word.endswith("ghi") and len(word) >= 5:
        out.append(word[:-3] + "go")
    elif word.endswith("go"):
        out.append(word[:-2] + "ghi")
    elif word.endswith("gio") and len(word) >= 5:
        out.append(word[:-1])
    elif word.endswith("gi") and len(word) >= 4:
        out.append(word + "o")
    elif word.endswith("e"):
        out.extend((word[:-1] + "a", word[:-1] + "i"))
    elif word.endswith("a"):
        out.append(word[:-1] + "e")
    elif word.endswith("o"):
        out.append(word[:-1] + "i")
    elif word.endswith("i"):
        out.extend((word[:-1] + "o", word[:-1] + "e"))
    return tuple(dict.fromkeys(v for v in out if v != word and len(v) >= 4))


@dataclass(frozen=True)
class Vocabulary:
    first: dict[str, tuple[str, ...]]     # head word at the start -> fitting classes
    last: dict[str, tuple[str, ...]]      # head word at the end
    connectives: frozenset[str]
    first_codes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    last_codes: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def _has_connective(self, tokens: list[str]) -> bool:
        return any(t in self.connectives for t in tokens[1:-1])

    def _resolve_first(self, token: str) -> str | None:
        if token in DEFINITE_ARTICLES:
            return None
        if token in self.first:
            return token
        for alt in italian_head_variants(token):
            if alt in self.first and alt not in DEFINITE_ARTICLES:
                return alt
        return None

    def head_classes(self, tokens: list[str]) -> tuple[str, ...]:
        """The classes a name's feature word fits; () for a one-word name, which has none."""
        if len(tokens) >= 2:
            head = self._resolve_first(tokens[0])
            if head is not None:
                return self.first[head]
        if len(tokens) >= 2 and tokens[-1] in self.last and not self._has_connective(tokens):
            return self.last[tokens[-1]]
        return ()

    def head_codes(self, tokens: list[str]) -> tuple[str, ...]:
        """The specific feature codes a name's feature word fits (e.g. 'isola' -> ISL/ISLET)."""
        if len(tokens) >= 2:
            head = self._resolve_first(tokens[0])
            if head is not None:
                return self.first_codes.get(head, ())
        if len(tokens) >= 2 and tokens[-1] in self.last and not self._has_connective(tokens):
            return self.last_codes.get(tokens[-1], ())
        return ()

    def core(self, tokens: list[str]) -> list[str] | None:
        """The tokens without a leading (or trailing) head word and its connectives."""
        conn = self.connectives | ELIDED_CONNECTIVES
        if len(tokens) >= 2 and self._resolve_first(tokens[0]) is not None:
            rest = tokens[1:]
            while len(rest) > 1 and rest[0] in conn:
                rest = rest[1:]
            return rest
        if len(tokens) >= 2 and tokens[-1] in self.last and not self._has_connective(tokens):
            rest = tokens[:-1]
            while len(rest) > 1 and rest[-1] in conn:
                rest = rest[:-1]
            return rest
        return None


def _compute_head_codes(con: duckdb.DuckDBPyConnection) -> tuple[dict, dict]:
    """Derive fitting `fcode`s per head word from GeoNames main names (cached on disk)."""
    rows = con.execute(f"""
        with h as (select word, position, classes from heads),
        t as (
            select p.fclass, p.fcode, string_split(k.key, ' ') as toks
            from names n join keys k using (key_id) join places p using (geonameid)
            where n.source = 'name' and p.fcode is not null and contains(k.key, ' ')
        ),
        pos as (
            select toks[1] as word, 'first' as position, fclass, fcode from t
            union all
            select toks[len(toks)] as word, 'last' as position, fclass, fcode from t
        ),
        matched as (
            select p.word, p.position, p.fcode, count(*) as c
            from pos p join h using (word, position)
            where list_contains(h.classes, p.fclass)
            group by 1, 2, 3
        ),
        totals as (select word, position, sum(c) as n from matched group by 1, 2)
        select m.word, m.position, list(m.fcode order by m.c desc)
        from matched m join totals tot using (word, position)
        where m.c >= {CODE_FIT_SHARE} * tot.n
        group by 1, 2
    """).fetchall()
    first_c, last_c = {}, {}
    for word, position, codes in rows:
        (first_c if position == "first" else last_c)[word] = _expand_siblings(codes)
    return first_c, last_c


def _compute_clean_first(
    con: duckdb.DuckDBPyConnection,
    coh_last: list[str],
    first_c: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Filter GeoNames `heads(position='first')` to real leading geographic feature nouns.

    In head-final languages (notably English), proper-noun modifiers precede the head
    ('Nora Creek', 'Nora Elementary School', 'Pirate Cove', 'Whale Island'), which causes
    raw `heads(position='first')` to absorb thousands of non-head proper nouns. Excluding
    rows whose trailing token is already a coherent trailing head and filtering pure-spot
    commercial chains ('Holiday Inn', 'Best Western') keeps only genuine leading heads.
    """
    rows = con.execute(
        f"""
        with t as (
            select p.fclass, p.fcode, string_split(k.key, ' ') as w
            from names n join keys k using (key_id) join places p using (geonameid)
            where n.source = 'name' and p.fclass is not null and contains(k.key, ' ')
        ),
        clean as (
            select w[1] as word, fclass, fcode
            from t
            where not list_contains(?, w[len(w)])
              and length(w[1]) >= 2
        ),
        counts as (select word, fclass, count(*) as c from clean group by 1, 2),
        totals as (
            select word, sum(c) as n,
                   sum(c) filter (where fclass not in {NAME_CLASSES}) as feat
            from counts group by 1
        ),
        noise_s as (
            select word,
                   count(*) filter (where list_contains(?, fcode)) as noisy
            from clean where fclass = 'S' group by 1
        )
        select t.word,
               list(c.fclass order by c.c desc) filter (
                   where c.c >= {FIT_SHARE} * t.n and c.fclass not in {NAME_CLASSES}
               ) as classes,
               coalesce(ns.noisy, 0)::double / greatest(1, t.feat) as noise_share
        from totals t join counts c using (word)
        left join noise_s ns using (word)
        where t.feat >= {MIN_NAMES} and t.feat >= 0.40 * t.n
        group by t.word, t.feat, ns.noisy
        """,
        [coh_last, sorted(_NOISY_SPOT_CODES)],
    ).fetchall()
    out: dict[str, tuple[str, ...]] = {}
    for word, classes, noise_share in rows:
        if not classes:
            continue
        cls = tuple(classes)
        if cls == ("S",):
            cds = first_c.get(word, ())
            # Drop commercial/school/hotel chains (> 75% noisy spot codes, or dominant codes
            # purely commercial like 'gran' -> ('HTL',)) while keeping architectural / rural
            # estate heads ('villa', 'castello', 'chateau', 'estancia', 'hacienda', 'chiesa').
            if (noise_share > 0.75
                    or (cds and all(code in _COMMERCIAL_HEAD_CODES for code in cds))
                    or (not _coherent_trailing(cls, cds) and noise_share > 0.50)):
                continue
        out[word] = cls
    return out


def _compute_italy_natural_first() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Statistically learn missing natural-feature leading heads from `italy.duckdb`
    (OSM/Overture/Wikidata) using the same frequency/dominance principle (no hand-written
    lists): captures Italian topographic heads that have < 50 main names in GeoNames
    ('fiume', 'bosco', 'foresta', 'stagno', 'golfo', 'isolotto', 'fosso', 'canale', ...)."""
    try:
        from georef.candidates import italy

        it_con = italy.shared()
    except Exception:  # noqa: BLE001
        return {}, {}
    if it_con is None:
        return {}, {}
    rows = it_con.execute(
        f"""
        with t as (
            select p.fclass, p.fcode, string_split(k.key, ' ') as w
            from names n join keys k using (key_id) join places p using (place_num)
            where p.fclass is not null and contains(k.key, ' ')
        ),
        counts as (
            select w[1] as word, fclass, count(*) as c
            from t where length(w[1]) >= 2 and not regexp_matches(w[1], '^[0-9]+$')
            group by 1, 2
        ),
        totals as (
            select word, sum(c) as n,
                   sum(c) filter (where fclass in ('T', 'H', 'V')) as nat
            from counts group by 1
        )
        select t.word,
               list(c.fclass order by c.c desc) filter (
                   where c.c >= {FIT_SHARE} * t.n and c.fclass in ('T', 'H', 'V')
               ) as classes
        from totals t join counts c using (word)
        where t.n >= 25 and t.nat >= 0.70 * t.n
        group by t.word
        """
    ).fetchall()
    cls_map = {w: tuple(cls) for w, cls in rows if cls}
    if not cls_map:
        return {}, {}
    code_rows = it_con.execute(
        f"""
        with t as (
            select p.fclass, p.fcode, string_split(k.key, ' ')[1] as word
            from names n join keys k using (key_id) join places p using (place_num)
            where p.fclass in ('T', 'H', 'V') and p.fcode is not null and contains(k.key, ' ')
        ),
        filtered as (
            select word, fcode, count(*) as c
            from t where list_contains(?, word)
            group by 1, 2
        ),
        totals as (select word, sum(c) as n from filtered group by 1)
        select f.word, list(f.fcode order by f.c desc)
        from filtered f join totals tot using (word)
        where f.c >= {CODE_FIT_SHARE} * tot.n
        group by 1
        """,
        [sorted(cls_map)],
    ).fetchall()
    codes_map = {w: _expand_siblings(cds) for w, cds in code_rows if cds}
    return cls_map, codes_map


def _load_head_metadata(
    con: duckdb.DuckDBPyConnection,
    cache_path: Path | None,
    raw_first: dict[str, tuple[str, ...]],
    raw_last: dict[str, tuple[str, ...]],
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Load or compute `(clean_first_classes, first_codes, last_codes)` with disk cache."""
    if cache_path and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if raw.get("version") == _CACHE_VERSION and "first_classes" in raw:
                return (
                    {k: tuple(v) for k, v in raw["first_classes"].items()},
                    {k: tuple(v) for k, v in raw["first"].items()},
                    {k: tuple(v) for k, v in raw["last"].items()},
                )
        except Exception:  # noqa: BLE001 - rebuild if stale/corrupt
            pass
    first_c, last_c = _compute_head_codes(con)
    all_last = sorted(raw_last)
    clean_first = _compute_clean_first(con, all_last, first_c)
    # Keep only words that existed in raw_first (or add supplementary natural heads from
    # Italy OSM/Overture/Wikidata when running against the shared default index).
    clean_first = {w: cls for w, cls in clean_first.items() if w in raw_first}
    if cache_path is not None:
        it_cls, it_codes = _compute_italy_natural_first()
        for w, cls in it_cls.items():
            if w not in clean_first:
                clean_first[w] = cls
                if w in it_codes:
                    first_c[w] = it_codes[w]
    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({
                    "version": _CACHE_VERSION,
                    "first_classes": clean_first,
                    "first": first_c,
                    "last": last_c,
                }),
                encoding="utf-8",
            )
        except OSError:
            pass
    return clean_first, first_c, last_c


#: Common Italian plural feature heads that map to the same feature class/codes as their singular.
ITALIAN_PLURAL_HEADS = {
    "isole": "isola", "monti": "monte", "laghi": "lago", "valli": "valle",
    "fiumi": "fiume", "punte": "punta", "coste": "costa", "boschi": "bosco",
    "grotte": "grotta", "torri": "torre", "stagni": "stagno", "torrenti": "torrente",
    "cime": "cima", "colli": "colle", "poggi": "poggio", "rocce": "rocca",
}


@lru_cache(maxsize=1)
def vocabulary(con=None) -> Vocabulary:
    from georef.candidates.index import DATABASE, shared

    cache_path = DATABASE.with_name("head_codes.json") if con is None else None
    con = con or shared()
    raw_first, raw_last = {}, {}
    for word, position, classes in con.execute(
            "select word, position, classes from heads").fetchall():
        (raw_first if position == "first" else raw_last)[word] = tuple(classes)
    conn = frozenset(w for (w,) in con.execute("select word from connectives").fetchall())
    first, first_c, last_c = _load_head_metadata(con, cache_path, raw_first, raw_last)
    # Remove definite articles, compass words, and connectives from leading heads.
    for drop_w in DEFINITE_ARTICLES | _COMPASS_NON_HEADS | conn:
        first.pop(drop_w, None)
    for pl, sg in ITALIAN_PLURAL_HEADS.items():
        if pl not in first and sg in first:
            first[pl] = first[sg]
            if sg in first_c:
                first_c[pl] = first_c[sg]
    first_c = {w: cds for w, cds in first_c.items() if w in first}
    last = {w: cls for w, cls in raw_last.items() if _coherent_trailing(cls, last_c.get(w, ()))}
    last_c = {w: cds for w, cds in last_c.items() if w in last}
    return Vocabulary(first=first, last=last, connectives=conn,
                      first_codes=first_c, last_codes=last_c)


def build_derived(con: duckdb.DuckDBPyConnection) -> None:
    """Tables built on the learned words: gazetteer cores and the word index.

    cores  every multi-word gazetteer key with its feature word (and the connectives next
           to it) stripped: "lago del fusaro" -> "fusaro", "col du mont cenis" ->
           "mont cenis", "fiume piave" -> "piave". The label often names a feature
           without the word GeoNames files it under.
    words  every word of three letters or more of every key of up to six words, so a
           name the label shortens ("Crea" for "Serralunga di Crea") can be found by
           the names that contain all its words.
    """
    con.execute("""create or replace table cores as
        with t as (select key_id, string_split(key, ' ') as w from keys where contains(key, ' ')),
        heads_first as (select word from heads where position = 'first'),
        heads_last as (select word from heads where position = 'last'),
        conn as (select word from connectives),
        lead0 as (select key_id, w[2:] as r from t where w[1] in (select word from heads_first)),
        lead1 as (select key_id, case when len(r) > 1 and r[1] in (select word from conn)
                                  then r[2:] else r end as r from lead0),
        lead2 as (select key_id, case when len(r) > 1 and r[1] in (select word from conn)
                                  then r[2:] else r end as r from lead1),
        trail0 as (select key_id, w[:len(w) - 1] as r from t
                   where w[len(w)] in (select word from heads_last)),
        trail1 as (select key_id, case when len(r) > 1 and r[len(r)] in (select word from conn)
                                   then r[:len(r) - 1] else r end as r from trail0)
        select core, key_id from (
            select array_to_string(r, ' ') as core, key_id from lead2
            union all select array_to_string(r, ' '), key_id from trail1)
        where length(core) >= 3
        order by core""")
    con.execute("""create or replace table words as
        select distinct word, key_id from (
            select unnest(string_split(key, ' ')) as word, key_id from keys
            where len(string_split(key, ' ')) <= 6)
        where length(word) >= 3
        order by word""")
