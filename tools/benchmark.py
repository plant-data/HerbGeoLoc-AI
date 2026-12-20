"""Freeze, run, and score a 100-sheet image-verified benchmark.

    uv run python tools/benchmark.py draw --n 100 --seed 20261123
    uv run python tools/benchmark.py run
    uv run python tools/benchmark.py score runs/bench-<time>.csv

`draw` samples 100 sheets stratified across collections from the frozen corpus snapshot
(requiring a sheet image link, excluding all fixtures and parent benchmark records, and
reading zero quarantined geographic columns) and writes:
  benchmark/sheets.csv   frozen sheet metadata + image links (never overwritten silently)
  benchmark/gold.csv     blank image-annotation sheet (no pipeline coordinates to anchor)
  benchmark/README.md    draw provenance, seed, sha256, and annotation rules

`run` executes Block 1 (Parser) and Block 3 (Locator) on benchmark/sheets.csv using the
shared reply caches (.cache/parse.jsonl and .cache/judge.jsonl) and writes predictions to
runs/bench-<timestamp>.csv.

`score` evaluates any predictions CSV against benchmark/gold.csv, reporting overall, Italy,
and foreign slices, uncertainty calibration (% inside radius), auto-accept precision, and
foreign-country check precision/recall.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import secrets
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import duckdb

from georef.locate import Locator
from georef.locate.evaluate import evaluate, format_report, load_gold, load_predictions
from georef.parsing import Parser

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(os.environ.get("GEOREF_CORPUS", ROOT.parent / "data/profiles/corpus.parquet"))

BENCH_DIR = ROOT / "benchmark"
DEFAULT_SHEETS = BENCH_DIR / "sheets.csv"
DEFAULT_GOLD = BENCH_DIR / "gold.csv"

SHEET_COLS = ["id", "occurrenceID", "source_file", "row_number", "collection",
              "recordedBy", "eventDate", "scientificName", "verbatimLocality",
              "sheet_image_link"]

GOLD_COLS = ["id", "occurrenceID", "collection", "sheet_image_link", "recordedBy",
             "eventDate", "sheet_locality", "true_country", "true_lat", "true_lon",
             "true_radius_m", "locatable", "notes"]

PRED_COLS = ["id", "occurrenceID", "collection", "recordedBy", "eventDate",
             "verbatimLocality", "transcription_risk", "status", "country", "foreign",
             "locality", "unmatchedToponyms", "decimalLatitude", "decimalLongitude",
             "coordinateUncertaintyInMeters", "minimumElevationInMeters",
             "maximumElevationInMeters", "places", "point_on", "reasons", "remarks",
             "georeferenceSources", "seconds"]


def _detect_columns(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute(
        f"describe select * from read_parquet('{CORPUS}/**/*.parquet', hive_partitioning=true)"
    ).fetchall()
    return {r[0] for r in rows}


def _stratified_draw(n: int, seed: int) -> list[dict]:
    if not CORPUS.exists():
        raise FileNotFoundError(f"corpus snapshot not found at {CORPUS}")
    exclude: list[str] = []
    parent_bench = CORPUS.parent.parent / "benchmark"
    con = duckdb.connect()
    cols = _detect_columns(con)

    img_col = ("sheet_image_link" if "sheet_image_link" in cols
               else "cover_image_link" if "cover_image_link" in cols else None)
    if img_col is None:
        raise RuntimeError("corpus has no sheet_image_link or cover_image_link column")
    taxon_sql = "scientificName" if "scientificName" in cols else "'' as scientificName"

    parent_filter = ""
    if parent_bench.exists() and list(parent_bench.glob("*.csv")):
        parent_filter = (
            f"and occurrenceID not in (select occurrenceID from "
            f"read_csv('{parent_bench}/*.csv', union_by_name=true, all_varchar=true))"
        )

    # Pull up to n rows per collection in deterministic hash order, then allocate
    # proportionally (at least 1 per non-empty collection while total <= n).
    raw = con.execute(f"""
        with eligible as (
            select source_file, row_number, occurrenceID, logical_collection,
                   recordedBy, eventDate, {taxon_sql},
                   trim(verbatimLocality) as verbatimLocality,
                   trim({img_col}) as sheet_image_link
            from read_parquet('{CORPUS}/**/*.parquet', hive_partitioning=true)
            where verbatimLocality is not null and trim(verbatimLocality) <> ''
              and {img_col} is not null and trim({img_col}) <> ''
              {parent_filter}
              and occurrenceID not in (select unnest(?))
        ),
        totals as (
            select logical_collection, count(*) as coll_n from eligible group by 1
        ),
        ranked as (
            select e.*, t.coll_n,
                   row_number() over (partition by e.logical_collection
                                      order by hash(e.occurrenceID || '{seed}')) as rn
            from eligible e join totals t using (logical_collection)
        )
        select source_file, row_number, occurrenceID, logical_collection,
               recordedBy, eventDate, scientificName, verbatimLocality,
               sheet_image_link, coll_n
        from ranked
        where rn <= {int(n)}
        order by logical_collection, rn
    """, [exclude]).fetchall()

    by_coll: dict[str, list[tuple]] = defaultdict(list)
    coll_sizes: dict[str, int] = {}
    for row in raw:
        coll = row[3] or "UNKNOWN"
        by_coll[coll].append(row)
        coll_sizes[coll] = int(row[9])

    total_eligible = sum(coll_sizes.values())
    if not total_eligible:
        raise RuntimeError("no eligible rows with non-empty verbatimLocality and image link")

    # Largest-remainder proportional allocation, minimum 1 per collection when len <= n.
    colls = sorted(by_coll)
    quotas: dict[str, int] = {}
    if len(colls) <= n:
        base = {c: 1 for c in colls}
        rem = n - len(colls)
        exact = {c: rem * coll_sizes[c] / total_eligible for c in colls}
        for c in colls:
            quotas[c] = min(len(by_coll[c]), base[c] + int(exact[c]))
        leftover = n - sum(quotas.values())
        for c in sorted(colls, key=lambda k: -(exact[k] - int(exact[k]))):
            if leftover <= 0:
                break
            if quotas[c] < len(by_coll[c]):
                quotas[c] += 1
                leftover -= 1
    else:
        for c in sorted(colls, key=lambda k: -coll_sizes[k])[:n]:
            quotas[c] = 1

    picked: list[dict] = []
    for c in colls:
        for row in by_coll[c][:quotas.get(c, 0)]:
            picked.append({
                "source_file": row[0],
                "row_number": row[1],
                "occurrenceID": row[2],
                "collection": row[3],
                "recordedBy": row[4] or "",
                "eventDate": str(row[5] or ""),
                "scientificName": row[6] or "",
                "verbatimLocality": row[7],
                "sheet_image_link": row[8],
            })

    # Stable display order by collection then occurrenceID, with a compact bench-001 id.
    picked.sort(key=lambda r: (r["collection"], r["occurrenceID"]))
    for i, r in enumerate(picked, 1):
        r["id"] = f"B{i:03d}"
    return picked


def cmd_draw(args: argparse.Namespace) -> int:
    out_dir: Path = args.out
    sheets_path = out_dir / "sheets.csv"
    gold_path = out_dir / "gold.csv"
    if sheets_path.exists() and not args.force:
        print(f"refusing to overwrite frozen benchmark at {sheets_path} (use --force to replace)",
              file=sys.stderr)
        return 1
    seed = args.seed if args.seed is not None else secrets.randbelow(10**9)
    rows = _stratified_draw(args.n, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    with sheets_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS)
        w.writeheader()
        w.writerows(rows)
    if not gold_path.exists() or args.force:
        with gold_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=GOLD_COLS)
            w.writeheader()
            for r in rows:
                w.writerow({
                    "id": r["id"], "occurrenceID": r["occurrenceID"],
                    "collection": r["collection"], "sheet_image_link": r["sheet_image_link"],
                    "recordedBy": r["recordedBy"], "eventDate": r["eventDate"],
                    "sheet_locality": "", "true_country": "", "true_lat": "", "true_lon": "",
                    "true_radius_m": "", "locatable": "", "notes": "",
                })
    sha = hashlib.sha256(sheets_path.read_bytes()).hexdigest()
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["collection"]] += 1
    breakdown = "\n".join(f"- `{c}`: {n}" for c, n in sorted(counts.items()))
    (out_dir / "README.md").write_text(
        f"# Frozen {len(rows)}-sheet image-verified benchmark\n\n"
        f"- Drawn: {datetime.now():%Y-%m-%d %H:%M}\n"
        f"- Seed: `{seed}`\n"
        f"- `sheets.csv` sha256: `{sha}`\n"
        f"- Excluded: parent `data/benchmark/*.csv`\n"
        f"- Quarantined geographic columns read: **none**\n\n"
        f"## Collection breakdown\n\n{breakdown}\n\n"
        f"## Annotation rules (`gold.csv`)\n\n"
        f"1. Read every locality **from `sheet_image_link` only**—never seed from old or new "
        f"pipeline outputs.\n"
        f"2. Fill `sheet_locality`, `true_country` (ISO-2, e.g. `IT`, `CH`, `AT`), "
        f"`true_lat`, `true_lon` (WGS84), optional `true_radius_m`, and `locatable` (`yes`/`no`).\n"
        f"3. Never tune prompt rules or heuristics on these sheets; use them only to measure "
        f"finished changes via `uv run python tools/benchmark.py run` and `score`.\n",
        encoding="utf-8",
    )
    print(f"froze {len(rows)} sheets in {out_dir} (seed={seed}, sha256={sha[:12]})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    sheets_path: Path = args.sheets
    if not sheets_path.exists():
        print(f"no benchmark sheets at {sheets_path}; run `benchmark.py draw` first",
              file=sys.stderr)
        return 1
    with sheets_path.open(encoding="utf-8", newline="") as f:
        sheets = list(csv.DictReader(f))
    if args.limit:
        sheets = sheets[:args.limit]

    parser = Parser(args.model, cache=ROOT / ".cache" / "parse.jsonl")
    locator = Locator(args.model, cache=ROOT / ".cache" / "judge.jsonl",
                      use_judge=not args.no_judge)
    out = args.out or (ROOT / "runs" / f"bench-{datetime.now():%Y%m%d-%H%M}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(sheets, 1):
        began = time.time()
        label = s["verbatimLocality"]
        parse = parser.parse(label)
        geo = locator.locate(parse, collection=s.get("collection") or None,
                             collector=s.get("recordedBy") or "",
                             date=s.get("eventDate") or "")
        dwc = geo.to_dwc()
        rows.append({
            "id": s.get("id") or f"B{i:03d}",
            "occurrenceID": s["occurrenceID"],
            "collection": s.get("collection") or "",
            "recordedBy": s.get("recordedBy") or "",
            "eventDate": s.get("eventDate") or "",
            "verbatimLocality": label,
            "transcription_risk": parse.transcription_risk or "",
            "status": geo.status,
            "country": geo.country or "",
            "foreign": geo.foreign,
            **{k: dwc[k] for k in PRED_COLS if k in dwc},
            "places": " | ".join(
                f"{t} -> " + (f"{c.name} [{c.fcode} {c.cc}/{c.admin2}]" if c else "none")
                for t, c in geo.places
            ),
            "point_on": "" if geo.point is None else (
                f"{geo.point.how}: " + " + ".join(c.name for c in geo.point.on)),
            "reasons": "; ".join(geo.reasons),
            "remarks": "; ".join(geo.remarks),
            "seconds": round(time.time() - began, 1),
        })
        tag = f"{geo.country or '-':2s}" + ("*" if geo.foreign else " ")
        print(f"[{i:3d}/{len(sheets)}] {geo.status:9s} {tag} {label[:65]!r}", flush=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")

    gold_path: Path = args.gold
    if gold_path.exists():
        rep = evaluate(load_gold(gold_path), load_predictions(out))
        if rep.annotated:
            print("\n" + format_report(rep))
        else:
            print(f"({gold_path} has 0 annotated rows yet; fill it from sheet images, then "
                  f"run `uv run python tools/benchmark.py score {out}`)")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    rep = evaluate(load_gold(args.gold), load_predictions(args.predictions))
    text = format_report(rep)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_draw = sub.add_parser("draw", help="freeze a stratified 100-sheet benchmark from the corpus")
    p_draw.add_argument("--n", type=int, default=100)
    p_draw.add_argument("--seed", type=int, default=None)
    p_draw.add_argument("--out", type=Path, default=BENCH_DIR)
    p_draw.add_argument("--force", action="store_true", help="overwrite an existing frozen draw")
    p_draw.set_defaults(func=cmd_draw)

    p_run = sub.add_parser("run", help="run blocks 1-3 on benchmark/sheets.csv")
    p_run.add_argument("--sheets", type=Path, default=DEFAULT_SHEETS)
    p_run.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--no-judge", action="store_true")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--out", type=Path, default=None)
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="score a predictions CSV against benchmark/gold.csv")
    p_score.add_argument("predictions", type=Path)
    p_score.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    p_score.add_argument("--out", type=Path, default=None, help="optional markdown report path")
    p_score.set_defaults(func=cmd_score)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
