"""Create a copy of georeferenced CSV file(s) with coordinates and georeference data
withheld for rows matching specified confidence level(s) (default: ``very_low``).

Preserves every original input row, all original/verbatim columns, ``locality``,
``localityFull``, ``habitat``, elevation fields, ``unmatchedToponyms``, and
``georeferenceProtocol``, while clearing coordinate/country fields and writing
consistent Darwin Core remarks:

- Compact (``*_small.csv``):
    ``confidence: none | confidence reason: coordinates withheld (<level> confidence)``
    ``| unmatched toponyms: <unmatched>``
- Full / batch CSV (``occurrence_georef.csv``, ``batch_XX_georef.csv``):
    ``status = abstained``, ``confidence = none``,
    ``confidenceReason = coordinates withheld (<level> confidence)``,
    ``georeferenceVerificationStatus = unable to georeference``,
    ``georeferenceRemarks = Unable to georeference: coordinates withheld (<level> confidence).``

Usage:
    # Default: withholds `very_low` rows, writing `<stem>_no_very_low.csv`:
    .venv/bin/python tools/strip_low_confidence.py \
      runs/fi_hee_batches/outputs/occurrence_georef.csv \
      runs/fi_hee_batches/outputs/occurrence_georef_small.csv

    # Custom output path:
    .venv/bin/python tools/strip_low_confidence.py input.csv --out cleaned.csv

    # Withhold multiple confidence tiers:
    .venv/bin/python tools/strip_low_confidence.py input.csv --levels very_low low
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

#: Georeference/routing columns blanked on withheld rows.
#: Preserved: all original input columns, `locality`, `localityFull`, `habitat`,
#: elevation columns, `unmatchedToponyms`, and `georeferenceProtocol`.
CLEAR_COLS: frozenset[str] = frozenset({
    "reviewPriority",
    "reviewReasons",
    "countryCode",
    "parsedToponyms",
    "decimalLatitude",
    "decimalLongitude",
    "geodeticDatum",
    "coordinateUncertaintyInMeters",
    "georeferencePath",
    "georeferencePathway",
    "georeferenceSources",
})

_REMARKS_CONF_RE = re.compile(r"\bconfidence:\s*([a-z_]+)\b", re.I)
_REMARKS_UNMATCHED_RE = re.compile(r"\bunmatched toponyms:\s*(.*)$", re.I)


def row_confidence(row: dict[str, str]) -> str:
    """Extract the confidence tier from `confidence` or compact `georeferenceRemarks`."""
    if "confidence" in row:
        return (row.get("confidence") or "").strip().lower() or "none"
    m = _REMARKS_CONF_RE.search(row.get("georeferenceRemarks") or "")
    return m.group(1).lower() if m else ""


def _extract_unmatched(row: dict[str, str]) -> str:
    if "unmatchedToponyms" in row:
        return (row.get("unmatchedToponyms") or "").strip() or "none"
    m = _REMARKS_UNMATCHED_RE.search(row.get("georeferenceRemarks") or "")
    return (m.group(1).strip() if m else "") or "none"


def default_out_path(src: Path, levels: tuple[str, ...]) -> Path:
    suffix_tag = "_no_" + "_".join(levels)
    return src.with_name(f"{src.stem}{suffix_tag}{src.suffix}")


def strip_csv(src: Path, dst: Path, levels: set[str]) -> tuple[int, int, list[str]]:
    """Copy `src` to `dst`, withholding coordinates on rows whose confidence is in `levels`."""
    csv.field_size_limit(sys.maxsize)
    total = 0
    withheld = 0
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    with src.open("r", encoding="utf-8", errors="replace", newline="") as fin:
        reader = csv.DictReader(fin)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {src}")
        fieldnames = list(reader.fieldnames)
        cols_to_clear = [c for c in fieldnames if c in CLEAR_COLS]
        is_compact = "confidence" not in fieldnames

        dst.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                total += 1
                conf = row_confidence(row)
                if conf in levels:
                    unmatched = _extract_unmatched(row)
                    reason = f"coordinates withheld ({conf} confidence)"
                    for col in cols_to_clear:
                        row[col] = ""
                    if is_compact:
                        if "georeferenceRemarks" in row:
                            row["georeferenceRemarks"] = (
                                f"confidence: none | confidence reason: {reason} "
                                f"| unmatched toponyms: {unmatched}"
                            )
                    else:
                        if "status" in row:
                            row["status"] = "abstained"
                        if "confidence" in row:
                            row["confidence"] = "none"
                        if "confidenceReason" in row:
                            row["confidenceReason"] = reason
                        if "foreign" in row:
                            row["foreign"] = "False"
                        if "georeferenceVerificationStatus" in row:
                            row["georeferenceVerificationStatus"] = "unable to georeference"
                        if "georeferenceRemarks" in row:
                            row["georeferenceRemarks"] = f"Unable to georeference: {reason}."
                    withheld += 1
                writer.writerow(row)

    tmp.replace(dst)
    return total, withheld, cols_to_clear


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Create CSV copies with coordinates withheld and standardized remarks on "
            "low-confidence rows."
        )
    )
    ap.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        help="One or more input georeferenced CSV files",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output CSV path (only valid for a single input file; "
            "default: <stem>_no_<levels>.csv)"
        ),
    )
    ap.add_argument(
        "--levels",
        nargs="+",
        default=["very_low"],
        help="Confidence tier(s) to withhold (default: very_low)",
    )
    args = ap.parse_args(argv)

    if args.out is not None and len(args.inputs) > 1:
        ap.error("--out can only be used with a single input CSV")

    levels_tuple = tuple(lv.strip().lower() for lv in args.levels if lv.strip())
    levels_set = set(levels_tuple)

    for src in args.inputs:
        dst = args.out or default_out_path(src, levels_tuple)
        total, withheld, cols = strip_csv(src, dst, levels_set)
        print(
            f"Wrote {dst} ({total} rows total, {withheld} withheld for {sorted(levels_set)}, "
            f"{len(cols)} cols blanked)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
