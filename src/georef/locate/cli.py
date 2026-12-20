"""`uv run locate "<label>"`: parse a label, choose its places, print the georeference.

    uv run locate "Calcari lungo la strada fra Pignone e Casale, presso il M. Serramarzo"
    uv run locate --json "Varena, in silva abiegna."
    uv run locate --collection TR --collector "..." --date 1890 "<label>"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from georef.locate import Locator
from georef.parsing import Parser

CACHE = Path(".cache")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label", nargs="+")
    ap.add_argument("--model", default=None)
    ap.add_argument("--collection", default=None)
    ap.add_argument("--collector", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--historical", action="store_true",
                    help="enable opt-in Latin/historical modernization (Stage 5)")
    ap.add_argument("--json", action="store_true", help="print the Darwin Core fields only")
    args = ap.parse_args(argv)
    label = " ".join(args.label)
    parse = Parser(args.model, cache=CACHE / "parse.jsonl").parse(label)
    geo = Locator(args.model, cache=CACHE / "judge.jsonl", use_judge=not args.no_judge,
                  use_historical=args.historical).locate(
        parse, collection=args.collection, collector=args.collector, date=args.date)
    if args.json:
        print(json.dumps(geo.to_dwc(), ensure_ascii=False, indent=2))
        return 0
    print(f"Label: {label}\n")
    for text, c in geo.places:
        if c is None:
            print(f"  {text:30s} -> (not found)")
        else:
            src = "" if c.source == "geonames" else f" ({c.source})"
            poly = f" [poly {c.extent_km:.1f} km]" if c.cc == "IT" and c.extent_km else ""
            print(f"  {text:30s} -> {c.name} [{c.fcode}, {c.cc}/{c.admin1}/{c.admin2}] "
                  f"{c.method}{src}{poly} {c.lat:.5f}, {c.lon:.5f}")
    print(f"\nStatus: {geo.status}" + (f"  ({'; '.join(geo.reasons)})" if geo.reasons else ""))
    if geo.country:
        scope = "foreign — GeoNames only" if geo.foreign else "Italy"
        print(f"Country: {geo.country} ({scope})")
    if geo.lat is not None:
        print(f"Point:  {geo.lat:.5f}, {geo.lon:.5f}  radius {geo.radius_m} m")
    lo, hi = geo.elevation
    if lo is not None:
        print(f"Elevation: {lo}-{hi} m")
    for r in geo.remarks:
        print(f"  - {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
