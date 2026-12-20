"""Global polygon bounding-box extents for GeoNames places (built from local Overture dumps).

Enriches GeoNames places worldwide (`geonameid > 0`) with real Overture polygon bounding
boxes (`bbox_ymin, bbox_xmin, bbox_ymax, bbox_xmax`) and Chapman & Wieczorek diameters
(`extent_km`), so non-Italian localities carry honest polygon-based uncertainty radii
instead of falling back to generic `TYPICAL_KM` defaults.

    .venv/bin/python -m georef.candidates.extents --build
    .venv/bin/python -m georef.candidates.extents --check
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
from georef.candidates import italy as _italy

ROOT = _geo.ROOT
SOURCE = Path(os.environ.get("GEOREF_GAZETTEER", ROOT.parent / "data" / "gazetteer"))
DATABASE = Path(os.environ.get("GEOREF_GLOBAL_EXTENTS", ROOT / "data" / "global_extents.duckdb"))
INDEX_VERSION = 1
MIN_POLY_DIAG_KM = 0.2

_LOCAL = threading.local()


def available() -> bool:
    return DATABASE.exists()


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if read_only and not DATABASE.exists():
        raise FileNotFoundError(
            f"no global extents index at {DATABASE}; run `python -m georef.candidates.extents --build`"
        )
    con = duckdb.connect(str(DATABASE), read_only=read_only)
    con.execute("SET memory_limit = '6GB'")
    threads = (os.environ.get("GEOREF_DUCKDB_THREADS") or "").strip()
    if threads.isdigit() and int(threads) > 0:
        con.execute(f"SET threads = {int(threads)}")
    return con


@lru_cache(maxsize=1)
def _root() -> duckdb.DuckDBPyConnection | None:
    return connect(read_only=True) if DATABASE.exists() else None


def shared() -> duckdb.DuckDBPyConnection | None:
    """Thread-safe read-only global extents DuckDB cursor, or None when not built."""
    root = _root()
    if root is None:
        return None
    cur = getattr(_LOCAL, "con", None)
    if cur is None:
        cur = root.cursor()
        _LOCAL.con = cur
    return cur


def clear_cache() -> None:
    _root.cache_clear()
    _LOCAL.con = None
    release.cache_clear()


@lru_cache(maxsize=1)
def release() -> dict:
    con = shared()
    if con is None:
        return {}
    row = con.execute("select json from manifest").fetchone()
    return json.loads(row[0]) if row else {}


def geonames_extents(
    geonameids: list[int], con=None,
) -> dict[int, tuple[float, tuple[float, float, float, float], str, str]]:
    """Return `{geonameid: (extent_km, (y0, x0, y1, x1), source, source_id)}` globally."""
    con = con or shared()
    if con is None or not geonameids:
        return {}
    uniq = sorted(set(geonameids))
    rows = con.execute(
        "select e.geonameid, e.extent_km, e.bbox_ymin, e.bbox_xmin, e.bbox_ymax, e.bbox_xmax, "
        "       e.source, e.source_id from geonames_extents e "
        "join (select unnest(?) as id) q on e.geonameid = q.id",
        [uniq],
    ).fetchall()
    return {
        gid: (ext, (y0, x0, y1, x1), src, sid)
        for gid, ext, y0, x0, y1, x1, src, sid in rows
    }


def build(source: Path = SOURCE, database: Path = DATABASE) -> dict:
    """Build `data/global_extents.duckdb` joining GeoNames places to Overture polygon bboxes."""
    began = time.time()
    ov_path = source / "overture.parquet"
    div_path = ROOT / "data" / "overture_division_bboxes.parquet"
    if not ov_path.exists():
        raise FileNotFoundError(f"missing Overture parquet directory at {ov_path}")
    if not _geo.DATABASE.exists():
        raise FileNotFoundError(f"missing GeoNames index at {_geo.DATABASE}")

    database.parent.mkdir(parents=True, exist_ok=True)
    tmp = database.with_suffix(".duckdb.tmp")
    if tmp.exists():
        tmp.unlink()

    con = duckdb.connect(str(tmp))
    con.execute("SET memory_limit = '10GB'")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"attach '{_geo.DATABASE}' as gn (read_only)")

    diag_expr = _italy._hav_sql("bbox_ymin", "bbox_xmin", "bbox_ymax", "bbox_xmax")
    gext_expr = _italy._extent_sql(
        "g.fclass", "m.bbox_ymin", "m.bbox_xmin", "m.bbox_ymax", "m.bbox_xmax",
    )

    # 1. Load real polygon bboxes from global Overture land/water/places (`overture.parquet`)
    #    PLUS global Overture `division_area` polygons (`overture_division_bboxes.parquet`)
    #    for countries, regions, counties, municipalities, cities, and neighborhoods.
    #    Skip antimeridian-wrapping spans (>180 deg lon) that would distort planar bboxes.
    ov_glob = str(ov_path / "**" / "*.parquet")
    sources_used = ["overture.parquet"]
    parts = [f"""
        select
            country_code as cc,
            {_geo.key_sql('name')} as k,
            feature_class as fclass,
            feature_code as fcode,
            0 as prio,
            'overture'::varchar as source,
            place_id as source_id,
            bbox_ymin, bbox_xmin, bbox_ymax, bbox_xmax,
            {diag_expr} as diag_km
        from read_parquet('{ov_glob}', hive_partitioning=true)
        where country_code is not null
          and name is not null
          and feature_class in ('A', 'P', 'H', 'T', 'L', 'V', 'S')
          and bbox_xmin is not null and bbox_xmax is not null
          and bbox_ymin is not null and bbox_ymax is not null
          and bbox_xmax > bbox_xmin and bbox_ymax > bbox_ymin
          and (bbox_xmax - bbox_xmin) <= 180.0
          and {diag_expr} >= {MIN_POLY_DIAG_KM}
    """]

    if div_path.exists():
        sources_used.append("overture_division_bboxes.parquet")
        # Map Overture division_area subtypes to GeoNames feature classes & codes:
        #   country/dependency -> A/PCLI
        #   region             -> A/ADM1
        #   county             -> A/ADM2
        #   localadmin         -> A/ADM3 (and also P for town/municipality match)
        #   locality           -> P/PPL  (and also A/ADM3 for municipality match)
        #   macrohood/neighborhood/microhood -> P/PPLX
        parts.append(f"""
            select
                cc,
                {_geo.key_sql('name')} as k,
                case
                    when subtype in ('country', 'dependency', 'region', 'county', 'localadmin')
                    then 'A' else 'P'
                end as fclass,
                case subtype
                    when 'country' then 'PCLI'
                    when 'dependency' then 'PCLD'
                    when 'region' then 'ADM1'
                    when 'county' then 'ADM2'
                    when 'localadmin' then 'ADM3'
                    when 'locality' then 'PPL'
                    else 'PPLX'
                end as fcode,
                0 as prio,
                'overture_div'::varchar as source,
                'ovdiv:' || source_id as source_id,
                bbox_ymin, bbox_xmin, bbox_ymax, bbox_xmax,
                {diag_expr} as diag_km
            from read_parquet('{div_path}')
            where cc is not null and name is not null
              and bbox_xmax > bbox_xmin and bbox_ymax > bbox_ymin
              and (bbox_xmax - bbox_xmin) <= 180.0
              and {diag_expr} >= {MIN_POLY_DIAG_KM}
        """)
        # Fallback cross-class mapping (lower priority so exact `locality` polygons always
        # win over enclosing units, e.g. City of Geneva 8 km beats Canton 38 km):
        #   - `locality`   -> A/ADM3 (prio 1)
        #   - `localadmin` -> P/PPL  (prio 1)
        #   - `region` (<= 60 km diag) -> P/PPLC (prio 2; strictly national-capital city-states
        #     like Berlin, Vienna, Prague, Oslo — never counties onto regular towns/cities).
        parts.append(f"""
            select
                cc,
                {_geo.key_sql('name')} as k,
                case when subtype = 'locality' then 'A' else 'P' end as fclass,
                case
                    when subtype = 'locality' then 'ADM3'
                    when subtype = 'localadmin' then 'PPL'
                    else 'PPLC'
                end as fcode,
                case when subtype in ('locality', 'localadmin') then 1 else 2 end as prio,
                'overture_div'::varchar as source,
                'ovdiv:' || source_id as source_id,
                bbox_ymin, bbox_xmin, bbox_ymax, bbox_xmax,
                {diag_expr} as diag_km
            from read_parquet('{div_path}')
            where ((subtype in ('locality', 'localadmin'))
                   or (subtype = 'region' and {diag_expr} <= 60.0))
              and cc is not null and name is not null
              and bbox_xmax > bbox_xmin and bbox_ymax > bbox_ymin
              and (bbox_xmax - bbox_xmin) <= 180.0
              and {diag_expr} >= {MIN_POLY_DIAG_KM}
        """)
        # Also join alternate names from local `units/overture_names.parquet` on division_id
        # so Latin/English/French/German/Italian names of countries, regions, and city-counties
        # match cleanly (even when Overture's primary name is in Greek/Cyrillic/Arabic/CJK).
        u_ov_names = source / "units" / "overture_names.parquet"
        if u_ov_names.exists():
            un_glob = str(u_ov_names / "**" / "*.parquet")
            sources_used.append("units/overture_names.parquet")
            div_diag = _italy._hav_sql(
                'd.bbox_ymin', 'd.bbox_xmin', 'd.bbox_ymax', 'd.bbox_xmax'
            )
            parts.append(f"""
                select
                    d.cc,
                    {_geo.key_sql('n.alternate_name')} as k,
                    'A'::varchar as fclass,
                    case d.subtype
                        when 'country' then 'PCLI'
                        when 'dependency' then 'PCLD'
                        when 'region' then 'ADM1'
                        when 'county' then 'ADM2'
                        else 'ADM3'
                    end as fcode,
                    0 as prio,
                    'overture_div'::varchar as source,
                    'ovdiv:' || d.source_id as source_id,
                    d.bbox_ymin, d.bbox_xmin, d.bbox_ymax, d.bbox_xmax,
                    {div_diag} as diag_km
                from read_parquet('{div_path}') d
                join read_parquet('{un_glob}', hive_partitioning=true) n
                  on n.place_id = d.division_id and n.country_code = d.cc
                where d.subtype in ('country', 'dependency', 'region', 'county', 'localadmin')
                  and n.alternate_name is not null
                  and length(n.alternate_name) between 2 and 80
                  and d.bbox_xmax > d.bbox_xmin and d.bbox_ymax > d.bbox_ymin
                  and (d.bbox_xmax - d.bbox_xmin) <= 180.0
                  and {div_diag} >= {MIN_POLY_DIAG_KM}
            """)
            parts.append(f"""
                select
                    d.cc,
                    {_geo.key_sql('n.alternate_name')} as k,
                    'P'::varchar as fclass,
                    case when d.subtype = 'region' then 'PPLC' else 'PPL' end as fcode,
                    case when d.subtype in ('locality', 'localadmin') then 1 else 2 end as prio,
                    'overture_div'::varchar as source,
                    'ovdiv:' || d.source_id as source_id,
                    d.bbox_ymin, d.bbox_xmin, d.bbox_ymax, d.bbox_xmax,
                    {div_diag} as diag_km
                from read_parquet('{div_path}') d
                join read_parquet('{un_glob}', hive_partitioning=true) n
                  on n.place_id = d.division_id and n.country_code = d.cc
                where ((d.subtype in ('locality', 'localadmin'))
                       or (d.subtype = 'region' and {div_diag} <= 60.0))
                  and n.alternate_name is not null
                  and length(n.alternate_name) between 2 and 80
                  and d.bbox_xmax > d.bbox_xmin and d.bbox_ymax > d.bbox_ymin
                  and (d.bbox_xmax - d.bbox_xmin) <= 180.0
                  and {div_diag} >= {MIN_POLY_DIAG_KM}
            """)

    con.execute("create temp table poly_raw as " + "\nunion all\n".join(parts))

    # 2. Match GeoNames places (all countries) against poly_raw on (cc, folded_name, fclass)
    #    requiring point containment (small rounding tolerance: 0.01 deg ~1 km for P/T/L/V/S,
    #    0.02 deg ~2 km for H, 0.10 deg for A). Prefer exact feature tier (PPLX -> neighborhoods,
    #    settlements -> locality before localadmin before neighborhood) and tightest matching
    #    polygon for P/T/L/V/S while keeping full polygon extent for A/H.
    tol_expr = "case when g.fclass = 'A' then 0.10 when g.fclass = 'H' then 0.02 else 0.01 end"
    con.execute(f"""
        create table geonames_extents as
        with gn_keys as (
            select distinct p.geonameid, p.cc, p.lat, p.lon, p.fclass, p.fcode,
                   k.key as k
            from gn.places p
            join gn.names n using (geonameid)
            join gn.keys k using (key_id)
            where p.cc is not null
              and p.fclass in ('A', 'P', 'H', 'T', 'L', 'V', 'S')
        ),
        matched as (
            select g.geonameid, g.lat, g.lon, p.source, p.source_id,
                   p.bbox_ymin, p.bbox_xmin, p.bbox_ymax, p.bbox_xmax,
                   p.diag_km,
                   row_number() over (
                       partition by g.geonameid
                       order by
                           case
                               when g.fclass = 'P' and g.fcode <> 'PPLX' and p.fcode = 'PPLX'
                               then 3 else p.prio
                           end asc,
                           (p.fcode = g.fcode) desc,
                           case when g.fclass in ('A', 'H') then -p.diag_km
                                else p.diag_km end asc,
                           p.source_id asc
                   ) as rn
            from gn_keys g
            join poly_raw p
              on p.cc = g.cc and p.k = g.k and p.fclass = g.fclass
            where g.lat between p.bbox_ymin - ({tol_expr}) and p.bbox_ymax + ({tol_expr})
              and g.lon between p.bbox_xmin - ({tol_expr}) and p.bbox_xmax + ({tol_expr})
              and (p.fcode <> 'PPLC' or g.fcode = 'PPLC')
              and (
                  g.fclass <> 'A'
                  or p.fcode = g.fcode
                  or (g.fcode in ('PCLI', 'PCLD', 'PCLF', 'PCLS', 'TERR') and p.fcode like 'PCL%')
              )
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

    n_ext = con.execute("select count(*) from geonames_extents").fetchone()[0]
    n_cc = con.execute("""
        select count(distinct g.cc)
        from geonames_extents e join gn.places g using (geonameid)
    """).fetchone()[0]
    by_class = con.execute("""
        select g.fclass, count(*)
        from geonames_extents e join gn.places g using (geonameid)
        group by 1 order by 2 desc
    """).fetchall()
    manifest = {
        "index_version": INDEX_VERSION,
        "built": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": sources_used,
        "counts": {
            "geonames_extents": n_ext,
            "countries": n_cc,
            "by_fclass": dict(by_class),
        },
        "seconds": round(time.time() - began),
    }
    con.execute("create table manifest as select ? as json", [json.dumps(manifest)])
    con.close()
    tmp.replace(database)
    clear_cache()
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.build:
        m = build()
        print(json.dumps(m, indent=2))
        return 0
    if args.check:
        if not available():
            print(f"not built: {DATABASE}")
            return 1
        print(json.dumps(release(), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
