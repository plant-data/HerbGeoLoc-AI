"""Deduplicate a DwC specimen file to unique localities, split into fixed-size batches,
georeference each batch, and join results back onto every original specimen row.

Usage:
    # 1. Deduplicate any CSV/TSV dataset to unique localities and split into batches of N:
    .venv/bin/python tools/run_batches.py \
      --src /path/to/dataset.csv \
      --dir runs/my_dataset \
      --locality-col verbatimLocality \
      --collection MYCOLL \
      --batch-size 3000 \
      --split

    # 2. Run one or more batches (staged: 4 parse workers, 2 locate/judge/dmg/hist workers):
    .venv/bin/python tools/run_batches.py --dir runs/my_dataset --batch 1

    # 3. Join all completed batch outputs back onto every row of --src:
    .venv/bin/python tools/run_batches.py --src /path/to/dataset.csv --dir runs/my_dataset --merge

    # Optional: test on a random subset of M unique localities in one command:
    .venv/bin/python tools/run_batches.py \
      --src /path/to/dataset.csv --dir runs/test_300 --locality-col verbatimLocality \
      --batch-size 300 --limit 300 --seed 20261127 --exclude-benchmark --split --batch 1
"""

from __future__ import annotations

import argparse
import csv
import pickle
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from georef.candidates.hints import DEFAULT_FOCUS, CoverHint, cover_from_fields, parse_focus
from georef.locate import (
    Georeference,
    Locator,
    _abstain_unanchored_garbled,
    _abstain_unconfirmed_foreign,
    corpus,
    damaged,
    historical,
)
from georef.parsing import Parser, server
from georef.parsing.schema import Parse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "data_to_test" / "occurrence.txt"
DEFAULT_DIR = ROOT / "runs" / "sardegna_batches"

UNIQUE_COLS = [
    "collectionCode",
    "verbatimLocality",
    "recordedBy",
    "eventDate",
    "sample_occurrenceID",
    "specimen_count",
]

COVER_COLS = [
    "cover_country",
    "cover_region",
    "cover_higher_geo",
    "cover_continent",
    "cover_subdivision",
]


def _row_cover(row: dict[str, str]) -> CoverHint | None:
    return cover_from_fields(
        country_code=row.get("cover_country") or row.get("add_loc_cover_countryCode") or "",
        state_province=row.get("cover_region") or row.get("add_loc_cover_stateProvince") or "",
        higher_geography=(
            row.get("cover_higher_geo") or row.get("add_loc_cover_higherGeography") or ""
        ),
        continent=row.get("cover_continent") or row.get("add_loc_cover_continent") or "",
        subdivision=row.get("cover_subdivision") or row.get("cover_Subdivision") or "",
    )

KEEP_INPUT_COLS = [
    "id",
    "occurrenceID",
    "catalogNumber",
    "collectionCode",
    "recordedBy",
    "eventDate",
    "scientificName",
    "verbatimLocality",
    "associatedMedia",
]

SMALL_CSV_PROTOCOL = "Georeferenced a posteriori using HerbGeoLoc 0.9"

SMALL_CSV_COLS = [
    "id",
    "occurrenceID",
    "catalogNumber",
    "collectionCode",
    "verbatimLocality",
    "countryCode",
    "locality",
    "habitat",
    "decimalLatitude",
    "decimalLongitude",
    "geodeticDatum",
    "coordinateUncertaintyInMeters",
    "minimumElevationInMeters",
    "maximumElevationInMeters",
    "georeferenceProtocol",
    "georeferenceRemarks",
]


def _format_small_row(row: dict[str, object]) -> dict[str, object]:
    """Project a full merged Darwin Core row into the compact `_small.csv` schema."""
    conf = str(row.get("confidence") or "").strip() or "none"
    reason = str(row.get("confidenceReason") or "").strip() or "none"
    unmatched = str(row.get("unmatchedToponyms") or "").strip() or "none"
    remarks = f"confidence: {conf} | confidence reason: {reason} | unmatched toponyms: {unmatched}"
    loc_full = str(row.get("localityFull") or "").strip()
    if not loc_full:
        loc_full = str(row.get("locality") or "").strip()
    return {
        "id": row.get("id", ""),
        "occurrenceID": row.get("occurrenceID", ""),
        "catalogNumber": row.get("catalogNumber", ""),
        "collectionCode": row.get("collectionCode", ""),
        "verbatimLocality": row.get("verbatimLocality", ""),
        "countryCode": row.get("countryCode", ""),
        "locality": loc_full,
        "habitat": row.get("habitat", ""),
        "decimalLatitude": row.get("decimalLatitude", ""),
        "decimalLongitude": row.get("decimalLongitude", ""),
        "geodeticDatum": row.get("geodeticDatum", ""),
        "coordinateUncertaintyInMeters": row.get("coordinateUncertaintyInMeters", ""),
        "minimumElevationInMeters": row.get("minimumElevationInMeters", ""),
        "maximumElevationInMeters": row.get("maximumElevationInMeters", ""),
        "georeferenceProtocol": SMALL_CSV_PROTOCOL,
        "georeferenceRemarks": remarks,
    }


def write_small_csv(full_csv: Path, small_csv: Path | None = None) -> Path:
    """Write the compact `<stem>_small.csv` projection alongside a final merged CSV."""
    csv.field_size_limit(sys.maxsize)
    target = small_csv or full_csv.with_name(f"{full_csv.stem}_small{full_csv.suffix}")
    tmp = target.with_suffix(".csv.tmp")
    n = 0
    with full_csv.open(encoding="utf-8", errors="replace", newline="") as fin, \
         tmp.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        w = csv.DictWriter(fout, fieldnames=SMALL_CSV_COLS)
        w.writeheader()
        for r in reader:
            w.writerow(_format_small_row(r))
            n += 1
    tmp.replace(target)
    print(f"Wrote compact CSV -> {target} ({n} rows, {len(SMALL_CSV_COLS)} cols)", flush=True)
    return target

DWC_COLS = [
    "status",
    "reviewPriority",
    "confidence",
    "confidenceReason",
    "reviewReasons",
    "countryCode",
    "foreign",
    "parsedToponyms",
    "locality",
    "localityFull",
    "habitat",
    "unmatchedToponyms",
    "decimalLatitude",
    "decimalLongitude",
    "geodeticDatum",
    "coordinateUncertaintyInMeters",
    "minimumElevationInMeters",
    "maximumElevationInMeters",
    "elevationUnitMissing",
    "georeferenceProtocol",
    "georeferencePath",
    "georeferencePathway",
    "georeferenceSources",
    "georeferenceVerificationStatus",
    "georeferenceRemarks",
]


def _detect_delimiter(path: Path) -> str:
    first = path.open(encoding="utf-8", errors="replace").readline()
    return "\t" if first.count("\t") >= first.count(",") else ","


def _load_benchmark_ids() -> set[str]:
    ids: set[str] = set()
    bench = ROOT / "benchmark" / "sheets.csv"
    if bench.exists():
        with bench.open(encoding="utf-8") as f:
            ids.update(r["occurrenceID"] for r in csv.DictReader(f) if r.get("occurrenceID"))
    return ids


def split_unique(
    src: Path,
    out_dir: Path,
    batch_size: int,
    locality_col: str = "verbatimLocality",
    default_collection: str = "",
    limit: int | None = None,
    seed: int | None = None,
    exclude_ids: set[str] | None = None,
) -> tuple[int, list[tuple[Path, int, int]]]:
    """Deduplicate `src` by (collectionCode, trimmed locality_col) and split into batches."""
    in_dir = out_dir / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    for old in in_dir.glob("batch_*.tsv"):
        old.unlink()

    delim = _detect_delimiter(src)
    csv.field_size_limit(sys.maxsize)

    unique_map: dict[tuple[str, str], dict[str, str | int]] = {}
    total_rows = 0
    empty_rows = 0
    excluded_rows = 0
    excl = exclude_ids or set()
    with src.open(encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delim)
        if reader.fieldnames and locality_col not in reader.fieldnames:
            raise ValueError(
                f"Locality column {locality_col!r} not found in {src.name}; "
                f"available columns: {', '.join(reader.fieldnames[:15])}..."
            )
        for row in reader:
            total_rows += 1
            oid = (row.get("occurrenceID") or "").strip()
            if excl and oid in excl:
                excluded_rows += 1
                continue
            lbl = (row.get(locality_col) or "").strip()
            if not lbl:
                empty_rows += 1
                continue
            col = (row.get("collectionCode") or "").strip() or default_collection
            key = (col, lbl)
            rec = unique_map.get(key)
            if rec is None:
                unique_map[key] = {
                    "collectionCode": col,
                    "verbatimLocality": lbl,
                    "recordedBy": (row.get("recordedBy") or "").strip(),
                    "eventDate": (row.get("eventDate") or "").strip(),
                    "sample_occurrenceID": oid,
                    "specimen_count": 1,
                }
            else:
                rec["specimen_count"] = int(rec["specimen_count"]) + 1
                # Fill collector/date if first specimen lacked them.
                if not rec["recordedBy"] and (row.get("recordedBy") or "").strip():
                    rec["recordedBy"] = (row.get("recordedBy") or "").strip()
                if not rec["eventDate"] and (row.get("eventDate") or "").strip():
                    rec["eventDate"] = (row.get("eventDate") or "").strip()

    records = list(unique_map.values())
    if seed is not None:
        random.Random(seed).shuffle(records)
    if limit is not None and limit > 0:
        records = records[:limit]
    created: list[tuple[Path, int, int]] = []
    for batch_no, start in enumerate(range(0, len(records), batch_size), 1):
        chunk = records[start:start + batch_size]
        path = in_dir / f"batch_{batch_no:02d}.tsv"
        with path.open("w", encoding="utf-8", newline="") as out:
            w = csv.DictWriter(out, fieldnames=UNIQUE_COLS, delimiter="\t")
            w.writeheader()
            w.writerows(chunk)
        specimens = sum(int(r["specimen_count"]) for r in chunk)
        created.append((path, len(chunk), specimens))
    if excluded_rows:
        print(f"Excluded {excluded_rows} benchmark/fixture rows.", flush=True)
    return total_rows, created


def _run_stage(
    indices: list[int], fn, label: str, locate_workers: int = 2, every: int = 50,
) -> float:
    t_st = time.time()
    total = len(indices)
    if total == 0:
        return 0.0
    if locate_workers > 1:
        with ThreadPoolExecutor(max_workers=locate_workers) as ex:
            for done, _ in enumerate(ex.map(fn, indices), 1):
                if done % every == 0 or done == total:
                    el = time.time() - t_st
                    rate = el / done
                    eta = rate * (total - done)
                    print(f"  {label:10s} {done:4d}/{total} "
                          f"(wall={el:.1f}s, {rate:.2f}s/rec, eta~{eta / 60:.1f}m)",
                          flush=True)
    else:
        for done, idx in enumerate(indices, 1):
            fn(idx)
            if done % every == 0 or done == total:
                el = time.time() - t_st
                rate = el / done
                eta = rate * (total - done)
                print(f"  {label:10s} {done:4d}/{total} "
                      f"(wall={el:.1f}s, {rate:.2f}s/rec, eta~{eta / 60:.1f}m)",
                      flush=True)
    return time.time() - t_st


def _batch_number(path: Path) -> int:
    m = re.search(r"batch_(\d+)", path.name)
    if not m:
        raise ValueError(f"Cannot parse batch number from {path.name}")
    return int(m.group(1))


def _stage2_ckpt_path(out_dir: Path, batch_no: int) -> Path:
    return out_dir / "outputs" / "stage2" / f"batch_{batch_no:02d}.pkl"


def _write_batch_csv(rows: list[dict[str, str]], states: list, out_csv: Path) -> tuple[Counter, Counter]:
    present_cover = [c for c in COVER_COLS if rows and c in rows[0]]
    out_cols = UNIQUE_COLS + present_cover + DWC_COLS
    st_counts: Counter[str] = Counter()
    path_counts: Counter[str] = Counter()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_cols)
        w.writeheader()
        for r, st in zip(rows, states, strict=True):
            geo: Georeference = st[0]
            dwc = geo.to_dwc()
            out_row: dict[str, object] = {c: r.get(c, "") for c in UNIQUE_COLS + present_cover}
            out_row["status"] = geo.status
            out_row["foreign"] = geo.foreign
            for c in DWC_COLS:
                if c in ("status", "foreign"):
                    continue
                v = dwc.get(c)
                out_row[c] = "" if v is None else v
            w.writerow(out_row)
            st_counts[str(out_row["status"])] += 1
            path_counts[str(out_row["georeferencePath"])] += 1
    tmp.replace(out_csv)
    return st_counts, path_counts


def run_stage1_stage2(
    batch_path: Path,
    ckpt_path: Path,
    prompt_version: str = "v7",
    workers: int = 4,
    locate_workers: int = 2,
    use_judge: bool = True,
    focus: frozenset[str] | None = DEFAULT_FOCUS,
) -> dict:
    """Run Stage 1 (parse) + Stage 2 (standard + judge) for one batch and save checkpoint."""
    csv.field_size_limit(sys.maxsize)
    delim = _detect_delimiter(batch_path)
    with batch_path.open(encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=delim))

    t0 = time.time()
    total_specimens = sum(int(r.get("specimen_count") or 1) for r in rows)
    unique_labels: list[str] = list(dict.fromkeys(
        (r.get("verbatimLocality") or "").strip() for r in rows
        if (r.get("verbatimLocality") or "").strip()
    ))
    focus_label = "world" if focus is None else ",".join(sorted(focus))
    print(f"=== {batch_path.name}: {len(rows)} unique localities "
          f"(covering {total_specimens} specimen rows, focus={focus_label}) ===", flush=True)

    parser = Parser(prompt_version=prompt_version, cache=ROOT / ".cache" / "parse.jsonl")
    locator = Locator(cache=ROOT / ".cache" / "judge.jsonl", use_judge=use_judge,
                      use_historical=False, focus=focus)

    # Stage 1: parse all unique labels with shared v6 prompt prefix.
    uncached_labels = [
        lbl for lbl in unique_labels
        if parser.cache.get(parser.cache.key(parser.prompt, parser.endpoint.model, lbl)) is None
    ]
    uncached_p1 = len(uncached_labels)
    if uncached_p1 > 0:
        server.ensure_mlx_server(
            parser.endpoint,
            max_prompt_cache_size=server.DEFAULT_STAGE2_CACHE_SIZE,
            prompt_cache_bytes=server.DEFAULT_PROMPT_CACHE_BYTES,
            prompt_concurrency=server.DEFAULT_PROMPT_CONCURRENCY,
            decode_concurrency=server.DEFAULT_DECODE_CONCURRENCY,
        )

    print(f"Stage 1 (parse {prompt_version}): {len(unique_labels)} unique labels "
          f"(uncached={uncached_p1}, workers={workers})...", flush=True)
    t_p1 = time.time()
    parses_by_label: dict[str, Parse] = {}
    cached_p1 = 0

    if workers > 1 and uncached_p1 > 1:
        warmup_lbl = uncached_labels[0]
        parses_by_label[warmup_lbl] = parser.parse(warmup_lbl)

    def _parse_one(lbl: str) -> tuple[str, Parse]:
        if lbl in parses_by_label:
            return lbl, parses_by_label[lbl]
        return lbl, parser.parse(lbl)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            done = 0
            for lbl, p in ex.map(_parse_one, unique_labels):
                parses_by_label[lbl] = p
                if p.cached:
                    cached_p1 += 1
                done += 1
                if done % 50 == 0 or done == len(unique_labels):
                    el = time.time() - t_p1
                    fresh = done - cached_p1
                    rate = (el / fresh) if fresh else 0.0
                    rem_est = rate * max(0, len(unique_labels) - done)
                    print(f"  parsed {done:4d}/{len(unique_labels)} "
                          f"(cached={cached_p1}, wall={el:.1f}s, fresh={rate:.2f}s/rec, "
                          f"eta~{rem_est / 60:.1f}m)", flush=True)
    else:
        for done, lbl in enumerate(unique_labels, 1):
            _, p = _parse_one(lbl)
            parses_by_label[lbl] = p
            if p.cached:
                cached_p1 += 1
            if done % 50 == 0 or done == len(unique_labels):
                el = time.time() - t_p1
                print(f"  parsed {done:4d}/{len(unique_labels)} "
                      f"(cached={cached_p1}, wall={el:.1f}s)", flush=True)

    p1_wall = time.time() - t_p1
    print(f"Stage 1 done in {p1_wall / 60:.1f}m ({p1_wall / max(1, len(unique_labels)):.2f}s/rec).",
          flush=True)

    if use_judge:
        server.ensure_mlx_server(
            locator.judge.endpoint,
            max_prompt_cache_size=server.DEFAULT_STAGE2_CACHE_SIZE,
            prompt_cache_bytes=server.DEFAULT_PROMPT_CACHE_BYTES,
            prompt_concurrency=server.DEFAULT_PROMPT_CONCURRENCY,
            decode_concurrency=server.DEFAULT_DECODE_CONCURRENCY,
        )

    n = len(rows)
    items = [
        (
            parses_by_label[(r.get("verbatimLocality") or "").strip()],
            (r.get("collectionCode") or "").strip() or None,
            (r.get("recordedBy") or "").strip(),
            (r.get("eventDate") or "").strip(),
            _row_cover(r),
        )
        for r in rows
    ]
    n_cover = sum(1 for it in items if it[4] is not None)
    if n_cover:
        print(f"  curator cover hints active on {n_cover}/{n} localities", flush=True)

    print(f"Stage 2 (standard + judge-locality-v1): {n} unique localities "
          f"(judge={'on' if use_judge else 'off'}, workers={locate_workers})...", flush=True)
    states: list = [None] * n

    def _s2(idx: int) -> None:
        p, col, rec, dt, cov = items[idx]
        states[idx] = locator._locate_standard(
            p, collection=col, collector=rec, date=dt, cover=cov)

    s2_wall = _run_stage(list(range(n)), _s2, "standard", locate_workers=locate_workers, every=50)
    payload = {
        "batch_name": batch_path.name,
        "rows": rows,
        "items": items,
        "states": states,
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = ckpt_path.with_suffix(".pkl.tmp")
    with tmp_ckpt.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_ckpt.replace(ckpt_path)
    print(f"Stage 2 checkpoint saved -> {ckpt_path} "
          f"(parse={p1_wall / 60:.1f}m, std={s2_wall / 60:.1f}m, total={(time.time() - t0) / 60:.1f}m)",
          flush=True)
    return payload


def finalize_batches(
    out_dir: Path,
    batch_nos: list[int],
    locate_workers: int = 2,
    use_judge: bool = True,
    use_historical: bool = False,
    stage3_judge: bool = True,
    use_damaged: bool = True,
    seed_corpus: corpus.CorpusIndex | None = None,
    seed_stage2_dirs: list[Path] | None = None,
    focus: frozenset[str] | None = DEFAULT_FOCUS,
) -> list[Path]:
    """Run cross-batch Stage 3 (corpus self-consistency) -> Stage 4 (damaged-v1) ->
    Stage 5 (opt-in historical-v1) across all Stage-2-completed batches, writing final CSVs."""
    t0 = time.time()
    need_llm = use_judge and (stage3_judge or use_damaged or use_historical)
    locator = Locator(cache=ROOT / ".cache" / "judge.jsonl", use_judge=need_llm,
                      use_historical=use_historical, focus=focus)
    if need_llm:
        server.ensure_mlx_server(
            locator.judge.endpoint,
            max_prompt_cache_size=server.DEFAULT_STAGE2_CACHE_SIZE,
            prompt_cache_bytes=server.DEFAULT_PROMPT_CACHE_BYTES,
            prompt_concurrency=server.DEFAULT_PROMPT_CONCURRENCY,
            decode_concurrency=server.DEFAULT_DECODE_CONCURRENCY,
        )

    loaded: list[tuple[int, dict]] = []
    cidx = corpus.CorpusIndex()
    if seed_corpus is not None:
        cidx.merge(seed_corpus)
    for sdir in (seed_stage2_dirs or ()):
        sdir_p = Path(sdir)
        for spkl in sorted(sdir_p.glob("batch_*.pkl")):
            with spkl.open("rb") as f:
                sdata = pickle.load(f)
            for r, st in zip(sdata["rows"], sdata["states"], strict=True):
                cidx.add_record(
                    st[0], st[1],
                    collector=(r.get("recordedBy") or "").strip(),
                    specimen_count=int(r.get("specimen_count") or 1),
                    date=(r.get("eventDate") or "").strip(),
                )
    for bno in sorted(batch_nos):
        ckpt = _stage2_ckpt_path(out_dir, bno)
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing Stage 2 checkpoint {ckpt}")
        with ckpt.open("rb") as f:
            data = pickle.load(f)
        loaded.append((bno, data))
        rows = data["rows"]
        states = data["states"]
        for r, st in zip(rows, states, strict=True):
            cidx.add_record(
                st[0], st[1],
                collector=(r.get("recordedBy") or "").strip(),
                specimen_count=int(r.get("specimen_count") or 1),
                date=(r.get("eventDate") or "").strip(),
            )
    cidx.build_keys()
    print(f"\n=== Cross-batch finalization ({len(loaded)} batch(es)): {cidx.summary()} ===",
          flush=True)

    # Flatten across all loaded batches so each LLM prompt stage stays 100% prompt-grouped!
    flat: list[tuple[int, int]] = []      # (loaded_idx, row_idx)
    for li, (_, data) in enumerate(loaded):
        for ri in range(len(data["states"])):
            flat.append((li, ri))
    total_n = len(flat)

    # Stage 3: Dataset self-consistency (high-confidence lexicon + empirical regional prior).
    corp_idxs = [
        fi for fi, (li, ri) in enumerate(flat)
        if corpus.should_rerun(
            loaded[li][1]["states"][ri][1],
            loaded[li][1]["states"][ri][0],
            corpus=cidx,
            hints=loaded[li][1]["states"][ri][2],
            collector=loaded[li][1]["items"][ri][2],
            date=loaded[li][1]["items"][ri][3],
        )
    ]
    print(f"Stage 3 (corpus self-consistency): {len(corp_idxs)}/{total_n} localities "
          f"(workers={locate_workers}, judge={'on' if (use_judge and stage3_judge) else 'off'})...",
          flush=True)
    corp_locator = locator if (use_judge and stage3_judge) else Locator(use_judge=False)
    corp_changed = 0

    def _s3(fi: int) -> None:
        nonlocal corp_changed
        li, ri = flat[fi]
        data = loaded[li][1]
        geo, p, hints, cands = data["states"][ri]
        _, col, rec, dt, _ = data["items"][ri]
        if corpus.recover(corp_locator, p, geo, hints, cands, cidx,
                          collection=col, collector=rec, date=dt):
            corp_changed += 1

    s3_wall = _run_stage(corp_idxs, _s3, "corpus", locate_workers=locate_workers, every=50)
    print(f"  corpus recovered/refined: {corp_changed} localities", flush=True)

    # Stage 4: Damaged-text recovery (`damaged-v1`) + abstention guards.
    s4_wall = 0.0
    if use_damaged:
        dmg_idxs = [
            fi for fi, (li, ri) in enumerate(flat)
            if loaded[li][1]["states"][ri][1].ok
            and damaged.should_recover(
                loaded[li][1]["states"][ri][1], loaded[li][1]["states"][ri][0],
            )
        ]
        print(f"Stage 4 (damaged-v1): {len(dmg_idxs)}/{total_n} localities "
              f"(workers={locate_workers})...", flush=True)

        def _s4(fi: int) -> None:
            li, ri = flat[fi]
            data = loaded[li][1]
            geo, p, hints, cands = data["states"][ri]
            _, col, rec, dt, _ = data["items"][ri]
            damaged.recover(p, geo, locator.judge, hints, col, rec, dt, cands)

        s4_wall = _run_stage(dmg_idxs, _s4, "damaged", locate_workers=locate_workers, every=25)
    else:
        print("Stage 4 (damaged-v1): skipped (use_damaged=False); running abstention guards.",
              flush=True)

    for _, data in loaded:
        for geo, p, hints, _ in data["states"]:
            if p.ok:
                _abstain_unconfirmed_foreign(geo, p, hints, focus=focus)
                _abstain_unanchored_garbled(geo, p, hints)

    # Stage 5: Opt-in Latin / historical modernization (`--historical` ONLY).
    s5_wall = 0.0
    if use_historical:
        hist_idxs = [
            fi for fi, (li, ri) in enumerate(flat)
            if loaded[li][1]["states"][ri][1].ok
            and historical.should_recover(
                loaded[li][1]["states"][ri][1],
                loaded[li][1]["states"][ri][0],
                loaded[li][1]["states"][ri][2],
                loaded[li][1]["items"][ri][3],
            )
        ]
        print(f"Stage 5 (historical-v1, opt-in): {len(hist_idxs)}/{total_n} localities "
              f"(workers={locate_workers})...", flush=True)

        def _s5(fi: int) -> None:
            li, ri = flat[fi]
            data = loaded[li][1]
            geo, p, hints, cands = data["states"][ri]
            _, col, rec, dt, _ = data["items"][ri]
            ok = historical.recover(p, geo, locator.judge, hints, col, rec, dt, cands)
            geo.pathway.append(
                "historical_recovery:recovered" if ok else "historical_recovery:declined"
            )

        s5_wall = _run_stage(hist_idxs, _s5, "historical", locate_workers=locate_workers, every=25)
    else:
        print("Stage 5 (historical-v1): disabled (pass --historical to enable).", flush=True)

    written: list[Path] = []
    tot_st: Counter[str] = Counter()
    tot_path: Counter[str] = Counter()
    for bno, data in loaded:
        out_csv = out_dir / "outputs" / f"batch_{bno:02d}_georef.csv"
        st_c, p_c = _write_batch_csv(data["rows"], data["states"], out_csv)
        tot_st.update(st_c)
        tot_path.update(p_c)
        written.append(out_csv)
        print(f"  wrote {out_csv.name}: status={dict(st_c)} · path={dict(p_c)}", flush=True)

    print(f"\nFINALIZED {len(written)} batch(es) ({total_n} unique localities) in "
          f"{(time.time() - t0) / 60:.1f}m (corpus={s3_wall / 60:.1f}m, "
          f"dmg={s4_wall / 60:.1f}m, hist={s5_wall / 60:.1f}m)", flush=True)
    print(f"Dataset totals: status={dict(tot_st)} · path={dict(tot_path)}", flush=True)
    return written


def run_batch(
    batch_path: Path,
    out_csv: Path,
    prompt_version: str = "v7",
    workers: int = 4,
    locate_workers: int = 2,
    use_judge: bool = True,
    use_historical: bool = False,
) -> Path:
    """Single-batch helper: runs Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 [-> Stage 5]."""
    out_dir = out_csv.parent.parent
    bno = _batch_number(batch_path)
    ckpt = _stage2_ckpt_path(out_dir, bno)
    run_stage1_stage2(
        batch_path, ckpt, prompt_version=prompt_version, workers=workers,
        locate_workers=locate_workers, use_judge=use_judge,
    )
    finalize_batches(
        out_dir, [bno], locate_workers=locate_workers, use_judge=use_judge,
        use_historical=use_historical,
    )
    return out_csv


def merge_batches(
    src: Path,
    out_dir: Path,
    out_csv: Path,
    locality_col: str = "verbatimLocality",
    default_collection: str = "",
) -> Path:
    """Join all completed `outputs/batch_*_georef.csv` back onto every row of `src`."""
    csv.field_size_limit(sys.maxsize)
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    batch_files = sorted((out_dir / "outputs").glob("batch_*_georef.csv"))
    for bf in batch_files:
        with bf.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                lookup[(r["collectionCode"], r["verbatimLocality"])] = r

    delim = _detect_delimiter(src)
    out_cols = KEEP_INPUT_COLS + DWC_COLS
    matched = 0
    missing = 0
    st_counts: Counter[str] = Counter()
    with src.open(encoding="utf-8", errors="replace", newline="") as fin, \
         out_csv.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin, delimiter=delim)
        w = csv.DictWriter(fout, fieldnames=out_cols)
        w.writeheader()
        for r in reader:
            lbl = (r.get(locality_col) or "").strip()
            col = (r.get("collectionCode") or "").strip() or default_collection
            out_row = {c: r.get(c, "") for c in KEEP_INPUT_COLS}
            if locality_col != "verbatimLocality" and not out_row.get("verbatimLocality"):
                out_row["verbatimLocality"] = lbl
            if not out_row.get("collectionCode") and col:
                out_row["collectionCode"] = col
            hit = lookup.get((col, lbl)) if lbl else None
            if hit is not None:
                matched += 1
                for c in DWC_COLS:
                    out_row[c] = hit.get(c, "")
                st_counts[hit.get("status", "")] += 1
            elif not lbl:
                geo = Georeference("", "abstained", reasons=[f"empty {locality_col}"])
                dwc = geo.to_dwc()
                out_row["status"] = geo.status
                out_row["foreign"] = geo.foreign
                for c in DWC_COLS:
                    if c not in ("status", "foreign"):
                        v = dwc.get(c)
                        out_row[c] = "" if v is None else v
                st_counts["abstained"] += 1
            else:
                missing += 1
                for c in DWC_COLS:
                    out_row[c] = ""
            w.writerow(out_row)

    print(f"Merged {len(batch_files)} batch file(s) ({len(lookup)} unique localities) onto "
          f"{out_csv}: {matched} rows matched, {missing} pending · status={dict(st_counts)}")
    write_small_csv(out_csv)
    return out_csv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="Input CSV/TSV specimen dataset")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                    help="Working directory for inputs/batch_XX.tsv and outputs/batch_XX_georef.csv")
    ap.add_argument("--locality-col", default="verbatimLocality",
                    help="Column name containing the locality text (default: verbatimLocality)")
    ap.add_argument("--collection", default="",
                    help="Fallback collection code when collectionCode column is empty/absent")
    ap.add_argument("--batch-size", type=int, default=3000,
                    help="Number of unique localities per batch (default: 3000)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional cap on total unique localities to keep when splitting")
    ap.add_argument("--seed", type=int, default=None,
                    help="Optional RNG seed to randomly shuffle unique localities before splitting")
    ap.add_argument("--exclude-benchmark", action="store_true",
                    help="Exclude occurrenceIDs in benchmark/sheets.csv")
    ap.add_argument("--split", action="store_true",
                    help="Deduplicate --src to unique localities and split into batches")
    ap.add_argument("--batch", type=int, nargs="+", default=None,
                    help="One or more 1-based batch numbers to georeference")
    ap.add_argument("--merge", action="store_true",
                    help="Join all completed batch outputs back onto every row of --src")
    ap.add_argument("--prompt", default="v7")
    ap.add_argument("--workers", type=int, default=4,
                    help="Stage 1 parse workers (default: 4)")
    ap.add_argument("--locate-workers", type=int, default=None,
                    help="Stages 2–5 locate/judge/corpus/damaged/historical workers (default: 2)")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--historical", action="store_true",
                    help="Enable opt-in Stage 5 Latin/historical modernization (disabled by default)")
    ap.add_argument("--finalize", action="store_true",
                    help="Run cross-batch Stage 3–5 from completed Stage 2 checkpoints")
    ap.add_argument("--single-batch", action="store_true",
                    help="Finalize each requested batch independently instead of waiting for all "
                         "batches to complete Stage 2")
    ap.add_argument("--stage2-only", action="store_true",
                    help="Run Stage 1+2 and save checkpoints only; defer Stage 3–5 finalization")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip requested batches that already have a Stage 2 checkpoint")
    ap.add_argument("--seed-stage2-dir", type=Path, action="append", default=None,
                    help="Repeatable path to an already-completed stage2/ dir whose high-conf "
                         "records seed Stage 3's CorpusIndex (lexicon + collector priors)")
    ap.add_argument("--focus", default="IT",
                    help="Dataset geographic focus: ISO-2 country code(s) like 'IT' or "
                         "'IT,CH,AT', or 'world' for global collections (default: IT)")
    args = ap.parse_args(argv)
    focus = parse_focus(args.focus)

    if args.split:
        excl = _load_benchmark_ids() if args.exclude_benchmark else None
        total_rows, created = split_unique(
            args.src,
            args.dir,
            args.batch_size,
            locality_col=args.locality_col,
            default_collection=args.collection,
            limit=args.limit,
            seed=args.seed,
            exclude_ids=excl,
        )
        total_uniq = sum(u for _, u, _ in created)
        print(f"Deduplicated {args.src.name} ({total_rows} specimen rows -> {total_uniq} unique "
              f"localities) into {len(created)} batches under {args.dir / 'inputs'}:", flush=True)
        for p, u, s in created:
            print(f"  {p.name}: {u:4d} unique localities (covering {s:5d} specimen rows)",
                  flush=True)

    loc_workers = (args.locate_workers if args.locate_workers is not None
                   else (args.workers if args.no_judge else 2))

    if args.batch:
        for bno in args.batch:
            in_path = args.dir / "inputs" / f"batch_{bno:02d}.tsv"
            if not in_path.exists():
                raise FileNotFoundError(f"{in_path} not found; run with --split first")
            ckpt = _stage2_ckpt_path(args.dir, bno)
            if args.skip_existing and ckpt.exists():
                print(f"[skip] batch_{bno:02d} already has Stage 2 checkpoint -> {ckpt}",
                      flush=True)
                continue
            run_stage1_stage2(
                in_path, ckpt, prompt_version=args.prompt, workers=args.workers,
                locate_workers=loc_workers, use_judge=not args.no_judge, focus=focus,
            )

        if args.stage2_only:
            print("\nStage 1+2 checkpoint run complete (--stage2-only; run --finalize when ready).",
                  flush=True)
        elif args.single_batch:
            for bno in args.batch:
                finalize_batches(
                    args.dir, [bno], locate_workers=loc_workers,
                    use_judge=not args.no_judge, use_historical=args.historical,
                    seed_stage2_dirs=args.seed_stage2_dir, focus=focus,
                )
        else:
            all_inputs = sorted((args.dir / "inputs").glob("batch_*.tsv"))
            all_bnos = [_batch_number(p) for p in all_inputs]
            missing = [b for b in all_bnos if not _stage2_ckpt_path(args.dir, b).exists()]
            if not missing:
                finalize_batches(
                    args.dir, all_bnos, locate_workers=loc_workers,
                    use_judge=not args.no_judge, use_historical=args.historical,
                    seed_stage2_dirs=args.seed_stage2_dir, focus=focus,
                )
            else:
                done_bnos = [b for b in all_bnos if b not in missing]
                print(
                    f"\nStage 2 completed for batch(es) {done_bnos}; waiting for remaining "
                    f"batch(es) {missing} to finish Stage 2 before cross-batch Stage 3 "
                    "(corpus self-consistency) -> Stage 4 (damaged-v1).",
                    flush=True,
                )
    elif args.finalize:
        all_inputs = sorted((args.dir / "inputs").glob("batch_*.tsv"))
        all_bnos = [_batch_number(p) for p in all_inputs]
        missing = [b for b in all_bnos if not _stage2_ckpt_path(args.dir, b).exists()]
        if missing:
            raise RuntimeError(
                f"Cannot finalize cross-batch Stage 3–5 yet: Stage 2 checkpoints missing for "
                f"batch(es) {missing}. Run --batch for those batches first."
            )
        finalize_batches(
            args.dir, all_bnos, locate_workers=loc_workers,
            use_judge=not args.no_judge, use_historical=args.historical,
            seed_stage2_dirs=args.seed_stage2_dir, focus=focus,
        )

    if args.merge:
        merge_batches(
            args.src,
            args.dir,
            args.dir / "outputs" / "occurrence_georef.csv",
            locality_col=args.locality_col,
            default_collection=args.collection,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
