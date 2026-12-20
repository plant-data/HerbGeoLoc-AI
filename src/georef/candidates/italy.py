"""Italy-only supplementary gazetteer (OSM + Overture + Wikidata) with polygon extents.

Built once from the parent project's gazetteer Parquet dumps (`osm`, `overture`, `wikidata`,
and `units/wikidata`) strictly filtered to `country_code = 'IT'`. Foreign countries never
enter this index and stay on GeoNames only.

    uv run italy-index --build          # ~20-40 s, ~250 MB
    uv run italy-index --check

Two things this adds for Italy:
  1. Missing Italian places and historical/bilingual names: rural localities (Polada,
     Campello Monti), valleys (Val Raccolana), alpine huts (Rifugi), peaks, farms
     (Masserie / Malghe), historical regions (Monferrato, Lunigiana, Cadore), Latin and
     bilingual aliases (Niederdorf - Villabassa, Sardigna/Sardegna).
  2. Real polygon/way extents (`extent_km`, `bbox_ymin/xmin/ymax/xmax`) from OSM and
     Overture geometries—both on Italy-index places AND mapped onto matching GeoNames IT
     places (`geonames_extents`), so features like Lago di Garda (~57 km), rivers, valleys,
     islands, parks and Italian comuni carry honest polygon-based uncertainty radii instead
     of generic `TYPICAL_KM` defaults.

`place_num` values are negative integers (-1, -2, ...) so they never collide with positive
GeoNames ids. Population is never stored.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import duckdb

from georef.candidates import index as _geo

ROOT = _geo.ROOT
SOURCE = Path(os.environ.get("GEOREF_GAZETTEER", ROOT.parent / "data" / "gazetteer"))
DATABASE = Path(os.environ.get("GEOREF_ITALY_INDEX", ROOT / "data" / "italy.duckdb"))
INDEX_VERSION = 1

#: Meaningful OSM/Wikidata spot features (alpine huts, farms/masserie, caves, botanical
#: gardens, castles, ruins, churches, monasteries). Urban buildings/houses are excluded.
KEEP_SPOT_CODES = ("HUT", "FRM", "CAVE", "GDN", "CSTL", "RUIN", "CH", "MSTY")

#: Overture IT natural, hydrographic and settlement codes that complement OSM Photon
#: (especially lakes like Lago di Garda, mountain ranges, valleys, forests, peaks, passes).
OVERTURE_CODES = ("LK", "MTS", "VAL", "ISL", "ISLET", "FRST", "LGN", "RSV", "GLCR", "RDGE",
                  "PASS", "PK", "STM", "SPNG", "PRK", "RESN", "BCH", "CLF", "MRSH", "PND",
                  "PPL", "PPLX")

#: Minimum bounding-box diagonal (km) to treat a bbox as a real polygon/way extent rather
#: than a synthetic ~1 m point box.
MIN_POLY_DIAG_KM = 0.2


def _hav_sql(la1: str, lo1: str, la2: str, lo2: str) -> str:
    """Haversine distance in km as a DuckDB SQL expression."""
    return (
        f"2.0 * 6371.0 * asin(sqrt(least(1.0, "
        f"pow(sin(radians(({la2}) - ({la1})) / 2.0), 2) + "
        f"cos(radians({la1})) * cos(radians({la2})) * "
        f"pow(sin(radians(({lo2}) - ({lo1})) / 2.0), 2))))"
    )


def _extent_sql(fclass: str, y0: str, x0: str, y1: str, x1: str) -> str:
    """Bounding-box polygon diameter: `max(width, height)` for compact settlements
    (`fclass = 'P'`), full bbox diagonal for linear/irregular/regional features.
    Matches `extent.polygon_radius_km` (radius = extent_km / 2) without off-center
    corner inflation."""
    mid_y = f"(({y0}) + ({y1})) / 2.0"
    mid_x = f"(({x0}) + ({x1})) / 2.0"
    w = _hav_sql(mid_y, x0, mid_y, x1)
    h = _hav_sql(y0, mid_x, y1, mid_x)
    diag = _hav_sql(y0, x0, y1, x1)
    return f"case when {fclass} = 'P' then greatest({w}, {h}) else {diag} end"


def available() -> bool:
    return DATABASE.exists()


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if read_only and not DATABASE.exists():
        raise FileNotFoundError(f"no Italy index at {DATABASE}; run `uv run italy-index --build`")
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
def _root() -> duckdb.DuckDBPyConnection | None:
    return connect(read_only=True) if DATABASE.exists() else None


def shared() -> duckdb.DuckDBPyConnection | None:
    """Thread-safe read-only Italy DuckDB cursor, or None when the index is not built."""
    root = _root()
    if root is None:
        return None
    cur = getattr(_LOCAL, "con", None)
    if cur is None:
        cur = root.cursor()
        _LOCAL.con = cur
        with _SHARED_LOCK:
            _SHARED_CON_IDS.add(id(cur))
    return cur


def is_shared_con(con) -> bool:
    return con is not None and id(con) in _SHARED_CON_IDS


def clear_cache() -> None:
    _root.cache_clear()
    _LOCAL.con = None
    release.cache_clear()


@lru_cache(maxsize=1)
def release() -> dict:
    con = shared()
    if con is None:
        return {}
    try:
        return json.loads(con.execute("select json from manifest").fetchone()[0])
    except Exception:  # noqa: BLE001 - provenance only
        return {}


def _parquet(path: Path) -> str:
    return f"read_parquet('{path}/**/*.parquet', hive_partitioning=true)"


def _wikidata_paths(source: Path) -> tuple[Path | None, Path | None]:
    """Prefer the richer side-wikidata dump if present; fall back to wikidata.parquet."""
    sides = sorted(source.glob("side-wikidata-*"), reverse=True)
    for d in sides:
        wp, wn = d / "wikidata.parquet", d / "wikidata_names.parquet"
        if wp.exists() and wn.exists():
            return wp, wn
    wp, wn = source / "wikidata.parquet", source / "wikidata_names.parquet"
    return (wp if wp.exists() else None), (wn if wn.exists() else None)


def build(source: Path = SOURCE, database: Path = DATABASE,
          geonames_db: Path = _geo.DATABASE) -> dict:
    """Build `data/italy.duckdb` from OSM, Overture and Wikidata IT Parquet dumps."""
    if not geonames_db.exists():
        raise FileNotFoundError(f"GeoNames index required at {geonames_db}")
    began = time.time()
    database.parent.mkdir(parents=True, exist_ok=True)
    tmp = database.with_suffix(".building.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute("SET memory_limit = '6GB'")
    con.execute(f"SET temp_directory = '{database.parent / 'tmp'}'")
    con.execute(f"attach '{geonames_db}' as gn (read_only)")

    spot_list = ", ".join(f"'{c}'" for c in KEEP_SPOT_CODES)
    ov_list = ", ".join(f"'{c}'" for c in OVERTURE_CODES)
    diag_expr = _hav_sql("bbox_ymin", "bbox_xmin", "bbox_ymax", "bbox_xmax")
    ext_expr = _extent_sql("feature_class", "bbox_ymin", "bbox_xmin", "bbox_ymax", "bbox_xmax")

    # 1. Stage all raw IT places with cleaned polygon extents.
    parts: list[str] = []
    sources_used: dict[str, str] = {}

    osm_p, osm_n = source / "osm.parquet", source / "osm_names.parquet"
    if osm_p.exists():
        sources_used["osm"] = str(osm_p)
        parts.append(f"""
            select place_id as source_id, 'osm' as source, 1 as prio, name,
                   latitude as lat, longitude as lon,
                   feature_class as fclass, feature_code as fcode,
                   elevation, wikidata, admin_names,
                   case when bbox_xmin is not null and bbox_xmax is not null
                             and bbox_ymin is not null and bbox_ymax is not null
                             and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then {ext_expr} else null end as extent_km,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_ymin else null end as bbox_ymin,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_xmin else null end as bbox_xmin,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_ymax else null end as bbox_ymax,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_xmax else null end as bbox_xmax
            from {_parquet(osm_p)}
            where country_code = 'IT' and name is not null and trim(name) <> ''
              and latitude is not null and longitude is not null
              and coalesce(feature_code, '') <> 'PCLH'
              and (feature_class <> 'S' or feature_code in ({spot_list}))
        """)

    ov_p, ov_n = source / "overture.parquet", source / "overture_names.parquet"
    if ov_p.exists():
        sources_used["overture"] = str(ov_p)
        parts.append(f"""
            select place_id as source_id, 'overture' as source, 2 as prio, name,
                   latitude as lat, longitude as lon,
                   feature_class as fclass, feature_code as fcode,
                   elevation, wikidata,
                   case when admin1_name is not null then [admin1_name]
                        else []::varchar[] end as admin_names,
                   case when bbox_xmin is not null and bbox_xmax is not null
                             and bbox_ymin is not null and bbox_ymax is not null
                             and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then {ext_expr} else null end as extent_km,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_ymin else null end as bbox_ymin,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_xmin else null end as bbox_xmin,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_ymax else null end as bbox_ymax,
                   case when bbox_xmin is not null and {diag_expr} >= {MIN_POLY_DIAG_KM}
                        then bbox_xmax else null end as bbox_xmax
            from {_parquet(ov_p)}
            where country_code = 'IT' and name is not null and trim(name) <> ''
              and latitude is not null and longitude is not null
              and coalesce(feature_code, '') <> 'PCLH'
              and feature_code in ({ov_list})
        """)

    wd_p, wd_n = _wikidata_paths(source)
    if wd_p is not None:
        sources_used["wikidata"] = str(wd_p)
        parts.append(f"""
            select place_id as source_id, 'wikidata' as source, 3 as prio, name,
                   latitude as lat, longitude as lon,
                   feature_class as fclass, feature_code as fcode,
                   elevation, wikidata, []::varchar[] as admin_names,
                   null::double as extent_km, null::double as bbox_ymin,
                   null::double as bbox_xmin, null::double as bbox_ymax,
                   null::double as bbox_xmax
            from {_parquet(wd_p)}
            where country_code = 'IT' and name is not null and trim(name) <> ''
              and latitude is not null and longitude is not null
              and coalesce(feature_code, '') <> 'PCLH'
              and (feature_class <> 'S' or feature_code in ({spot_list}))
        """)

    uwd_p = source / "units" / "wikidata.parquet"
    uwd_n = source / "units" / "wikidata_names.parquet"
    if uwd_p.exists():
        sources_used["units_wikidata"] = str(uwd_p)
        parts.append(f"""
            select place_id as source_id, 'wikidata' as source, 3 as prio, name,
                   latitude as lat, longitude as lon,
                   feature_class as fclass, feature_code as fcode,
                   elevation, wikidata, []::varchar[] as admin_names,
                   null::double as extent_km, null::double as bbox_ymin,
                   null::double as bbox_xmin, null::double as bbox_ymax,
                   null::double as bbox_xmax
            from {_parquet(uwd_p)}
            where country_code = 'IT' and name is not null and trim(name) <> ''
              and latitude is not null and longitude is not null
              and coalesce(feature_code, '') <> 'PCLH'
        """)

    if not parts:
        raise FileNotFoundError(f"no Italy OSM/Overture/Wikidata Parquet found under {source}")

    con.execute("create temp table raw_places as " + "\nunion all\n".join(parts))

    # 2. Map Italian region & province names to GeoNames IT admin1 / admin2 codes.
    con.execute(f"""
        create temp table it_adm1 as
        select distinct {_geo.key_sql('n.name')} as k, p.admin1
        from gn.places p join gn.names n using (geonameid)
        where p.cc = 'IT' and p.fcode = 'ADM1' and p.admin1 is not null
    """)
    con.execute(f"""
        create temp table it_adm2 as
        select distinct {_geo.key_sql('n.name')} as k, p.admin1, p.admin2
        from gn.places p join gn.names n using (geonameid)
        where p.cc = 'IT' and p.fcode = 'ADM2'
          and p.admin1 is not null and p.admin2 is not null
    """)
    con.execute(f"""
        create temp table raw_admin_tokens as
        select source_id,
               {_geo.key_sql('trim(part)')} as k
        from (
            select source_id, unnest(regexp_split_to_array(a, '\\s*/\\s*|\\s+-\\s+')) as part
            from (select source_id, unnest(admin_names) as a from raw_places
                  where len(admin_names) > 0)
        )
        where length(trim(part)) >= 3
    """)
    con.execute("""
        create temp table resolved_admin as
        select t.source_id,
               coalesce(min(a2.admin1), min(a1.admin1)) as admin1,
               min(a2.admin2) as admin2
        from raw_admin_tokens t
        left join it_adm2 a2 on a2.k = t.k
        left join it_adm1 a1 on a1.k = t.k
        group by t.source_id
    """)

    # 3. Deduplicate across OSM / Overture / Wikidata on (folded name, fclass, ~1 km grid)
    #    keeping the row with the largest real polygon extent, then source priority.
    con.execute(f"""
        create temp table dedup_map as
        with keyed as (
            select r.*, a.admin1, a.admin2, {_geo.key_sql('r.name')} as main_key,
                   concat_ws('|', {_geo.key_sql('r.name')}, coalesce(r.fclass, ''),
                             cast(round(r.lat, 2) as varchar),
                             cast(round(r.lon, 2) as varchar)) as group_key
            from raw_places r
            left join resolved_admin a using (source_id)
            where regexp_matches({_geo.key_sql('r.name')}, '[a-z]')
        ),
        ranked as (
            select *,
                   row_number() over (
                       partition by group_key
                       order by (extent_km is not null) desc,
                                coalesce(extent_km, 0.0) desc,
                                prio asc,
                                (admin2 is not null) desc,
                                (elevation is not null) desc,
                                source_id asc
                   ) as rn
            from keyed
        ),
        winners as (
            select -row_number() over (order by source_id) as place_num,
                   group_key, source, source_id, name, lat, lon, fclass, fcode,
                   admin1, admin2, elevation, extent_km,
                   bbox_ymin, bbox_xmin, bbox_ymax, bbox_xmax
            from ranked where rn = 1
        )
        select k.source_id as raw_source_id, w.place_num, w.source, w.source_id, w.name,
               w.lat, w.lon, w.fclass, w.fcode, w.admin1, w.admin2, w.elevation,
               w.extent_km, w.bbox_ymin, w.bbox_xmin, w.bbox_ymax, w.bbox_xmax
        from keyed k join winners w using (group_key)
    """)

    con.execute("""
        create table places as
        select distinct place_num, source, source_id, name, lat, lon, fclass, fcode,
               'IT'::varchar as cc, admin1, admin2, elevation, extent_km,
               bbox_ymin, bbox_xmin, bbox_ymax, bbox_xmax
        from dedup_map
        order by place_num
    """)

    # 4. Collect all main names, bilingual split halves, and alternate/historic/Latin names.
    name_parts = ["""
        select place_num, name, null::varchar as lang, false as historic
        from places
    """]
    # Split bilingual Italian/German/Slovene/Sardinian names ("Campello Monti / Kampel",
    # "Niederdorf - Villabassa", "Sardigna/Sardegna"), strictly 2-part names (never paths).
    name_parts.append("""
        select place_num, trim(part) as name, null::varchar as lang, false as historic
        from (
            select place_num, unnest(string_split(name, '/')) as part
            from places
            where contains(name, '/') and len(string_split(name, '/')) = 2
              and length(name) <= 60
            union all
            select place_num, unnest(string_split(name, ' - ')) as part
            from places
            where contains(name, ' - ') and not contains(name, '/')
              and len(string_split(name, ' - ')) = 2 and length(name) <= 60
              and fclass in ('P', 'A')
        )
        where length(trim(part)) >= 3
    """)
    for npath in (osm_n, ov_n, wd_n, uwd_n):
        if npath is not None and npath.exists():
            name_parts.append(f"""
                select m.place_num, n.alternate_name as name, n.isolanguage as lang,
                       coalesce(n.is_historic, false) as historic
                from {_parquet(npath)} n
                join dedup_map m on m.raw_source_id = n.place_id
                where n.country_code = 'IT'
                  and n.alternate_name is not null
                  and length(n.alternate_name) between 2 and 80
            """)

    con.execute("create temp table raw_names as " + "\nunion all\n".join(name_parts))
    con.execute(f"""
        create temp table folded_names as
        select place_num, min(name) as name, key, min(lang) as lang,
               bool_and(historic) as historic
        from (
            select place_num, name, {_geo.key_sql('name')} as key, lang, historic
            from raw_names
            union all
            select place_num, name, {_geo.key_de_sql('name')} as key, lang, historic
            from raw_names where regexp_matches(lower(name), '[äöü]')
        )
        where regexp_matches(key, '[a-z]') and length(key) <= 80
        group by place_num, key
    """)
    con.execute("""
        create table keys as
        select row_number() over (order by key) as key_id, key,
               replace(key, ' ', '') as ckey, length(key) as len
        from (select distinct key from folded_names)
    """)
    con.execute("""
        create table names as
        select f.place_num, f.name, k.key_id, f.lang, f.historic
        from folded_names f join keys k using (key)
        order by k.key_id
    """)
    con.execute("create table ckeys as select ckey, key_id from keys order by ckey")
    con.execute("""
        create table grams as
        select gram, key_id from (
            select key_id, substr(p, unnest(range(1, length(p) - 1)), 3) as gram
            from (select key_id, '##' || key || '##' as p from keys where len <= 60)
        )
        order by gram, key_id
    """)

    # Copy GeoNames' learned heads & connectives so core stripping behaves identically.
    con.execute("create table heads as select * from gn.heads")
    con.execute("create table connectives as select * from gn.connectives")
    from georef.candidates import features

    features.build_derived(con)

    # 5. Match GeoNames IT places to real OSM/Overture Italy polygon extents.
    #    Require the GeoNames point to lie inside the polygon bbox (small rounding margin:
    #    0.01 deg ~1 km for P/T/L/V, 0.02 deg ~2 km for H, 0.10 deg for A). Prefer the
    #    tightest matching polygon for settlements/localized features and the full extent
    #    for admin units and hydrographic features.
    gext_expr = _extent_sql("g.fclass", "m.bbox_ymin", "m.bbox_xmin",
                            "m.bbox_ymax", "m.bbox_xmax")
    tol_expr = "case when g.fclass = 'A' then 0.10 when g.fclass = 'H' then 0.02 else 0.01 end"
    con.execute(f"""
        create table geonames_extents as
        with gn_it as (
            select p.geonameid, p.lat, p.lon, p.fclass, p.fcode,
                   {_geo.key_sql('n.name')} as k
            from gn.places p join gn.names n using (geonameid)
            where p.cc = 'IT' and p.fclass in ('A', 'P', 'H', 'T', 'L', 'V')
        ),
        poly_it as (
            select p.place_num, p.source, p.source_id, p.fclass, p.fcode,
                   p.extent_km, p.bbox_ymin, p.bbox_xmin, p.bbox_ymax, p.bbox_xmax,
                   k.key as k
            from places p
            join names n using (place_num)
            join keys k using (key_id)
            where p.extent_km is not null
        ),
        matched as (
            select g.geonameid, g.lat, g.lon, p.source, p.source_id,
                   p.extent_km as raw_extent_km,
                   p.bbox_ymin, p.bbox_xmin, p.bbox_ymax, p.bbox_xmax,
                   row_number() over (
                       partition by g.geonameid
                       order by (p.fcode = g.fcode) desc,
                                case when g.fclass in ('A', 'H') then -p.extent_km
                                     else p.extent_km end asc,
                                p.source_id asc
                   ) as rn
            from gn_it g
            join poly_it p on p.k = g.k and p.fclass = g.fclass
            where g.lat between p.bbox_ymin - ({tol_expr}) and p.bbox_ymax + ({tol_expr})
              and g.lon between p.bbox_xmin - ({tol_expr}) and p.bbox_xmax + ({tol_expr})
              and (g.fclass <> 'A' or p.fcode = g.fcode)
        )
        select m.geonameid,
               {gext_expr} as extent_km,
               m.bbox_ymin, m.bbox_xmin, m.bbox_ymax, m.bbox_xmax,
               m.source, m.source_id
        from matched m
        join gn.places g using (geonameid)
        where m.rn = 1
        order by m.geonameid
    """)

    counts = {t: con.execute(f"select count(*) from {t}").fetchone()[0]
              for t in ("places", "names", "keys", "grams", "cores", "words",
                        "geonames_extents")}
    counts["places_with_polygon"] = con.execute(
        "select count(*) from places where extent_km is not null").fetchone()[0]
    manifest = {
        "index_version": INDEX_VERSION,
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": sources_used,
        "counts": counts,
        "seconds": round(time.time() - began),
    }
    con.execute("create table manifest as select ? as json", [json.dumps(manifest)])
    con.close()
    tmp.replace(database)
    clear_cache()
    return manifest


# --------------------------------------------------------------------------------------
# Lookups (same views as GeoNames, strictly Italy)
# --------------------------------------------------------------------------------------


def places_for(key_ids: list[int], con=None) -> dict[int, list[tuple]]:
    """Return raw Italy place tuples grouped by key_id."""
    con = con or shared()
    if con is None or not key_ids:
        return {}
    uniq_kids = sorted(set(key_ids))
    named = con.execute(
        "select n.key_id, n.place_num, n.name, n.lang, n.historic "
        "from names n join (select unnest(?) as id) q on n.key_id = q.id",
        [uniq_kids],
    ).fetchall()
    if not named:
        return {}
    ids = sorted({r[1] for r in named})
    place = {
        r[0]: r for r in con.execute(
            "select p.place_num, p.source, p.source_id, p.name, p.lat, p.lon, p.fclass, p.fcode, "
            "p.cc, p.admin1, p.admin2, p.elevation, p.extent_km, p.bbox_ymin, p.bbox_xmin, "
            "p.bbox_ymax, p.bbox_xmax "
            "from places p join (select unnest(?) as id) q on p.place_num = q.id",
            [ids],
        ).fetchall()
    }
    out: dict[int, list[tuple]] = {}
    for key_id, pid, matched, lang, historic in named:
        p = place.get(pid)
        if p:
            out.setdefault(key_id, []).append((pid, p[1], p[2], p[3], matched, lang, historic,
                                               *p[4:]))
    return out


def geonames_extents(geonameids: list[int],
                     con=None) -> dict[int, tuple[float, tuple[float, float, float, float],
                                                  str, str]]:
    """Real Italy polygon extents mapped onto GeoNames IT ids: {gid: (km, bbox, src, id)}."""
    con = con or shared()
    if con is None or not geonameids:
        return {}
    pos = sorted({int(g) for g in geonameids if g > 0})
    if not pos:
        return {}
    rows = con.execute(
        "select e.geonameid, e.extent_km, e.bbox_ymin, e.bbox_xmin, e.bbox_ymax, e.bbox_xmax, "
        "e.source, e.source_id from geonames_extents e "
        "join (select unnest(?) as id) q on e.geonameid = q.id",
        [pos],
    ).fetchall()
    return {
        gid: (ext, (y0, x0, y1, x1), src, sid)
        for gid, ext, y0, x0, y1, x1, src, sid in rows
        if ext is not None and y0 is not None
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or inspect the Italy OSM+Wikidata index.")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--db", type=Path, default=DATABASE)
    args = ap.parse_args(argv)
    if args.build:
        m = build(args.source, args.db)
        print(json.dumps(m, indent=2))
        return 0
    if args.check or not args.build:
        con = connect(read_only=True) if args.db == DATABASE else duckdb.connect(str(args.db),
                                                                                 read_only=True)
        print(json.dumps(json.loads(con.execute("select json from manifest").fetchone()[0]),
                         indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
