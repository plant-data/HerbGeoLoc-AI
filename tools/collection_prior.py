"""Per collection, the share of countries its labels name outright: a weak prior for lone names.

For a sample of each collection's labels (verbatimLocality only, never a geographic
column), every capitalised word or word pair of four letters or more is looked up
exactly among the MAIN names of countries and first-level units in GeoNames (a name two
countries share counts for neither; second-level units are left out, being namesakes of
common words: "Flora" is a district of Suriname, "Valle" a Norwegian municipality), and
every two-letter capital code in parentheses among second-level unit codes. A label counts for
the countries it names; the prior is each country's share of the labels that named one.
No model, no ranking: a rough count, which is all a weak prior needs.

    uv run python tools/collection_prior.py            # writes data/collection_prior.json
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

from georef.candidates import index

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(os.environ.get("GEOREF_CORPUS", ROOT.parent / "data/profiles/corpus.parquet"))

SAMPLE = 3000
MIN_NAMED = 25
MIN_SHARE = 0.02
WORD = re.compile(r"[A-ZÀ-Þ][\w'’-]{3,}(?:\s+[A-ZÀ-Þ][\w'’-]{3,})?")
CODE = re.compile(r"\(([A-Z]{2})\)")


def main() -> int:
    con = duckdb.connect()
    rows = con.execute(f"""
        select logical_collection, verbatimLocality from (
            select logical_collection, verbatimLocality,
                   row_number() over (partition by logical_collection
                                      order by hash(occurrenceID || 'prior')) as n
            from read_parquet('{CORPUS}/**/*.parquet', hive_partitioning=true)
            where verbatimLocality is not null)
        where n <= {SAMPLE}""").fetchall()
    terms = {t for _, label in rows for t in WORD.findall(label)}
    keys = dict(zip(sorted(terms), (k for k, _ in index.query_keys(sorted(terms))), strict=True))
    gi = index.shared()
    unit_cc = defaultdict(set)
    for key, cc in gi.execute(f"""
            select distinct {index.key_sql('name')} as key, cc from places
            where fcode in ('PCLI', 'PCLD', 'PCLF', 'PCLS', 'TERR', 'ADM1')
              and length(name) >= 4
              and {index.key_sql('name')} in (select unnest(?))""",
            [sorted(set(keys.values()))]).fetchall():
        unit_cc[key].add(cc)
    code_cc = defaultdict(set)
    for code, cc in gi.execute("select distinct admin2, cc from places where fcode = 'ADM2' "
                               "and regexp_matches(admin2, '^[A-Z]{2}$')").fetchall():
        code_cc[code].add(cc)
    counts: dict[str, Counter] = defaultdict(Counter)
    named: Counter = Counter()
    for coll, label in rows:
        ccs = set()
        for t in WORD.findall(label):
            # Only a name that points to one country: "Flora" (a district of Suriname)
            # and "Genova" (also a Colombian unit) say nothing.
            if len(unit_cc.get(keys[t], ())) == 1:
                ccs |= unit_cc[keys[t]]
        for code in CODE.findall(label):
            if len(code_cc.get(code, ())) == 1:
                ccs |= code_cc[code]
        if ccs:
            named[coll] += 1
            counts[coll].update(ccs)
    prior = {coll: {cc: round(n / named[coll], 3) for cc, n in c.most_common()
                    if n / named[coll] >= MIN_SHARE}
             for coll, c in counts.items() if named[coll] >= MIN_NAMED}
    out = index.ROOT / "data" / "collection_prior.json"
    out.write_text(json.dumps(prior, indent=1, sort_keys=True))
    for coll in sorted(prior):
        top = ", ".join(f"{cc} {s:.0%}" for cc, s in list(prior[coll].items())[:4])
        print(f"{coll:10s} {named[coll]:5d} of {SAMPLE} name a country: {top}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
