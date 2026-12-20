"""The GeoNames name index: every name of every place, searchable exactly and by edit distance.

Built once from the GeoNames Parquet tables (`allCountries` and `alternateNames`) into one
derived DuckDB file. The Parquet stays canonical; the index is rebuilt from it.

    uv run candidates-index --build          # ~5 min, ~3 GB
    uv run candidates-index --check

Tables
  places   one row per GeoNames place: id, main name, point, feature class and code,
           country, admin1, admin2, elevation. Population is deliberately NOT copied:
           no ranking in this block may use it.
  names    one row per (place, key): the main name, the ASCII name and every alternate
           name, with the alternate's language and its historic / colloquial / short
           flags. Pseudo-names (links, postal codes, airport and Wikidata codes) are left
           out. A name with a German umlaut also gets its "oe" spelling as a second key, so
           "Oetztal" meets "Ötztal".
  keys     the distinct keys with at least one Latin letter, sorted, with their compact
           form (no spaces: "castel nuovo" meets "castelnuovo") and length; `ckeys` the
           same sorted by compact form.
  grams    padded 3-letter chunks of every key, for the fuzzy search (`search.fuzzy`).

The key is `KEY_SQL`: lower case, accents stripped, ß/æ/œ written out, every run of
non-alphanumerics one space. Queries are keyed by the same SQL, so the two sides can
never fold differently.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import unicodedata
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[3]
#: Where the GeoNames Parquet lives; the parent project's snapshot by default.
SOURCE = Path(os.environ.get("GEOREF_GEONAMES", ROOT.parent / "data" / "gazetteer"))
DATABASE = Path(os.environ.get("GEOREF_INDEX", ROOT / "data" / "geonames.duckdb"))
INDEX_VERSION = 1

#: Alternate "names" that are not names.
PSEUDO_LANGUAGES = ("link", "post", "iata", "icao", "faac", "wkdt", "unlc", "tcid", "abbr",
                    "fr_1793", "phon", "piny")


def key_sql(x: str) -> str:
    """The one fold, as SQL over the expression `x`."""
    spelled = (f"replace(replace(replace(replace(lower({x}), 'ß', 'ss'), 'æ', 'ae'), "
               "'œ', 'oe'), 'ø', 'o')")
    return (f"trim(regexp_replace(strip_accents({spelled}), '[^[:alnum:]]+', ' ', 'g'))")


def key_de_sql(x: str) -> str:
    """The same fold with German umlauts written as ae / oe / ue first."""
    umlauts = f"replace(replace(replace(lower({x}), 'ä', 'ae'), 'ö', 'oe'), 'ü', 'ue')"
    return key_sql(umlauts)


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if read_only and not DATABASE.exists():
        raise FileNotFoundError(f"no index at {DATABASE}; run `uv run candidates-index --build`")
    con = duckdb.connect(str(DATABASE), read_only=read_only)
    con.execute("SET memory_limit = '4GB'")
    threads = (os.environ.get("GEOREF_DUCKDB_THREADS") or "").strip()
    if threads.isdigit() and int(threads) > 0:
        con.execute(f"SET threads = {int(threads)}")
    return con


_LOCAL = threading.local()
_SHARED_CON_IDS: set[int] = set()
_SHARED_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _root() -> duckdb.DuckDBPyConnection:
    return connect(read_only=True)


def shared() -> duckdb.DuckDBPyConnection:
    """Thread-safe read-only DuckDB cursor backed by one shared database per process."""
    cur = getattr(_LOCAL, "con", None)
    if cur is None:
        cur = _root().cursor()
        _LOCAL.con = cur
        with _SHARED_LOCK:
            _SHARED_CON_IDS.add(id(cur))
    return cur


def is_shared_con(con) -> bool:
    return con is None or id(con) in _SHARED_CON_IDS


_NON_ASCII_ALNUM = re.compile(r"[^0-9A-Za-z]+")


def _fold_ascii_key(text: str) -> str:
    s = (
        text.lower()
        .replace("ß", "ss")
        .replace("æ", "ae")
        .replace("œ", "oe")
        .replace("ø", "o")
    )
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return _NON_ASCII_ALNUM.sub(" ", s).strip()


@lru_cache(maxsize=65536)
def _query_key_pair(text: str) -> tuple[str, str]:
    if not text:
        return ("", "")
    de = text.lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    return (_fold_ascii_key(text), _fold_ascii_key(de))


def query_keys(texts: list[str], con=None) -> list[tuple[str, str]]:
    """(key, key_de) for each text, matching `key_sql` / `key_de_sql` identically."""
    return [_query_key_pair(t or "") for t in texts]


def build(source: Path = SOURCE, database: Path = DATABASE) -> dict:
    began = time.time()
    database.parent.mkdir(parents=True, exist_ok=True)
    tmp = database.with_suffix(".building.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute("SET memory_limit = '6GB'")
    con.execute(f"SET temp_directory = '{database.parent / 'tmp'}'")
    geo = f"read_parquet('{source / 'geonames.parquet'}/**/*.parquet', hive_partitioning=true)"
    alt = (f"read_parquet('{source / 'alternate_names.parquet'}/**/*.parquet', "
           "hive_partitioning=true)")
    pseudo = ", ".join(f"'{p}'" for p in PSEUDO_LANGUAGES)

    con.execute(f"""create table places as select geonameid, name, latitude as lat,
        longitude as lon, feature_class as fclass, feature_code as fcode,
        country_code as cc, admin1_code as admin1, admin2_code as admin2,
        coalesce(elevation, dem) as elevation from {geo} order by geonameid""")
    con.execute(f"""create table raw_names as
        select geonameid, name, 'name' as source, null::varchar as lang,
               false as historic, false as colloquial, false as short from {geo}
        union all
        select geonameid, asciiname, 'ascii', null, false, false, false from {geo}
          where asciiname is not null and asciiname <> name
        union all
        select geonameid, alternate_name, 'alt', isolanguage, coalesce(is_historic, false),
               coalesce(is_colloquial, false), coalesce(is_short, false) from {alt}
          where coalesce(isolanguage, '') not in ({pseudo})
            and alternate_name is not null and length(alternate_name) <= 80""")
    con.execute(f"""create table names as
        select geonameid, name, key, min(source) as source, min(lang) as lang,
               bool_and(historic) as historic, bool_and(colloquial) as colloquial,
               bool_and(short) as short
        from (select *, {key_sql('name')} as key from raw_names
              union all
              select *, {key_de_sql('name')} as key from raw_names
                where regexp_matches(lower(name), '[äöü]'))
        where regexp_matches(key, '[a-z]')
        group by geonameid, name, key""")
    con.execute("drop table raw_names")
    con.execute("""create table keys as
        select row_number() over (order by key) as key_id, key,
               replace(key, ' ', '') as ckey, length(key) as len
        from (select distinct key from names)""")
    con.execute("create table names2 as select n.*, k.key_id from names n join keys k using (key) "
                "order by k.key_id")
    con.execute("drop table names")
    con.execute("alter table names2 rename to names")
    # Padded 3-letter chunks: '##key##' gives len+2 chunks; an edit touches at most 3 of
    # them, a transposition at most 4 (`search.fuzzy` relies on that bound).
    con.execute("""create table grams as
        select gram, key_id from (
          select key_id, substr(p, unnest(range(1, length(p) - 1)), 3) as gram
          from (select key_id, '##' || key || '##' as p from keys where len <= 60))
        order by gram, key_id""")
    con.execute("create table gram_df as select gram, count(*) as n from grams group by gram")
    # No ART indexes: they would hold the 140M gram rows in memory. Every table is sorted
    # on the column it is searched by, so DuckDB's per-block min/max skips the rest.
    con.execute("create table ckeys as select ckey, key_id from keys order by ckey")
    from georef.candidates import features

    features.learn(con)
    features.build_derived(con)
    counts = {t: con.execute(f"select count(*) from {t}").fetchone()[0]
              for t in ("places", "names", "keys", "grams", "heads", "cores", "words")}
    release = source / "release.json"
    manifest = {
        "index_version": INDEX_VERSION,
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": str(source),
        "geonames_release": json.loads(release.read_text()) if release.exists() else None,
        "counts": counts,
        "seconds": round(time.time() - began),
    }
    con.execute("create table manifest as select ? as json", [json.dumps(manifest)])
    con.close()
    tmp.replace(database)
    return manifest


def manifest(con=None) -> dict:
    con = con or shared()
    return json.loads(con.execute("select json from manifest").fetchone()[0])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or check the GeoNames name index.")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        print(json.dumps(build(), indent=2))
    if args.check or not args.build:
        print(json.dumps(manifest(connect()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
