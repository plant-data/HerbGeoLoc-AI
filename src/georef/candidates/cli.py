"""`uv run candidates "<label>"`: parse a label, then list GeoNames candidates per place.

    uv run candidates "Sella di Borgo V. (TN) sponde del Torr. Maggio.*"
    uv run candidates --places "Villa Gantina" "Carnia"      # skip the parser
"""

from __future__ import annotations

import argparse
from pathlib import Path

from georef.candidates.retrieve import retrieve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label", nargs="*")
    ap.add_argument("--places", nargs="+", help="place names, without parsing a label")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    if args.places:
        places = [(p, p) for p in args.places]
    else:
        from georef.parsing import Parser

        result = Parser(args.model, cache=Path(".cache/parse.jsonl")).parse(" ".join(args.label))
        if not result.ok:
            print(f"parse failed: {result.error}")
            return 1
        places = [(p.query, p.text) for p in result.places]
    for query, cands in retrieve(places).items():
        print(f"{query}")
        for c in cands[:args.top]:
            km = "" if c.km is None else f" {c.km:.0f} km from the label's other places"
            print(f"  {c.geonameid:>9} {c.name} [{c.fcode}, {c.cc}/{c.admin1}/{c.admin2}] "
                  f"{c.method}{f' +{c.edits}' if c.edits else ''} via {c.matched!r}"
                  f" ctx{c.context}{km}")
        if not cands:
            print("  (nothing in GeoNames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
