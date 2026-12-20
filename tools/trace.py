"""Run one label through every block and write an HTML page showing what each step saw.

    uv run python tools/trace.py "Calcari lungo la strada fra Pignone e Casale, ..."
    uv run python tools/trace.py --collection TR --date 1890 "<label>"
    uv run python tools/trace.py --serve            # a form at http://localhost:8765

The page shows, in order: the parser's reply and what the validator refused (block 1);
the label's hints and every place's twenty GeoNames candidates with how each was found
(block 2); the per-reading scores, the best combination per site and its coherence, the
judge's calls with the shortlist it was shown, the re-choices that followed, the point and
its radius parts, the routing and the Darwin Core fields (block 3); and a map.

Nothing here changes a decision: the pipeline's own functions are wrapped and their
inputs and outputs recorded, so the page shows the run `uv run locate` would make. Pages
are written to `runs/trace/` and opened in the browser (`--no-open` to skip). The map
loads Leaflet and OpenStreetMap tiles in the browser; the pipeline itself stays local.
"""

from __future__ import annotations

import argparse
import html
import importlib
import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import georef.locate as L
from georef.candidates import italy
from georef.candidates import judge as J
from georef.candidates.hints import Hints, language_countries
from georef.locate import damaged as D
from georef.locate import geometry as G
from georef.locate import historical as H
from georef.locate.extent import has_polygon, km_between, size_km
from georef.locate.route import feature_label
from georef.parsing import Parser
from georef.parsing import client as _client
from georef.parsing import server as _server

#: the module, not the function `georef.locate.choose` that shadows it
C = importlib.import_module("georef.locate.choose")

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
OUT = ROOT / "runs" / "trace"
CONTEXT = {0: "in the named province", 1: "in the named region", 2: "in the label's country",
           3: "no context", 4: "outside the label's country"}
FIT = {0: "fits", 1: "no feature word", 2: "does not fit"}
COLOURS = ["#2a6fdb", "#d1495b", "#2e9e6a", "#e08a1e", "#7b4fc9", "#1f9bb0", "#b5517f",
           "#6b7a1f"]


# ----------------------------------------------------------------------------------------
# Recording: the pipeline's functions wrapped, nothing changed
# ----------------------------------------------------------------------------------------


@dataclass
class Trace:
    retrieves: list[dict] = field(default_factory=list)
    chooses: list[dict] = field(default_factory=list)
    judges: list[dict] = field(default_factory=list)
    recoveries: list[dict] = field(default_factory=list)
    point: G.Point | None = None
    seconds: dict[str, float] = field(default_factory=dict)


T = Trace()
_retrieve, _choose = L.retrieve, L.choose
_ask_locality = J.Judge.ask_locality
_ask_damaged = D._ask_damaged
_ask_historical = H._ask_historical


def _t_retrieve(places, *a, **kw):
    t = time.perf_counter()
    out = _retrieve(places, *a, **kw)
    T.retrieves.append({"places": list(places), "country": kw.get("country"), "result": out,
                        "seconds": time.perf_counter() - t})
    return out


def _t_choose(candidates, elevation_m=None, fixed=None, span_pairs=None):
    out = _choose(candidates, elevation_m, fixed=fixed, span_pairs=span_pairs)
    # Record the place texts from the most recent retrieve when counts match.
    place_texts: list[str] = []
    if T.retrieves and len(T.retrieves[-1]["places"]) == len(out.options):
        place_texts = [t or q for q, t in T.retrieves[-1]["places"]]
    T.chooses.append({"fixed": dict(fixed or {}), "choice": out, "elevation": elevation_m,
                      "span_pairs": sorted(span_pairs or ()), "place_texts": place_texts,
                      "n_judged": len(T.judges)})
    return out


def _t_ask_locality(self, label, options, *a, **kw):
    t = time.perf_counter()
    v = _ask_locality(self, label, options, *a, **kw)
    T.judges.append({"place": "full locality",
                     "shown": J.render_localities(options[:J.MAX_LOCALITIES]), "verdict": v,
                     "seconds": time.perf_counter() - t, "n_chosen": len(T.chooses)})
    return v


def _t_ask_damaged(judge, label, resolved, neighbors, collector, date, collection):
    t = time.perf_counter()
    picked, look_in, reason = _ask_damaged(
        judge, label, resolved, neighbors, collector, date, collection,
    )
    T.recoveries.append({
        "kind": "damaged-v1",
        "resolved": resolved,
        "shown": D._render_spans(neighbors),
        "picked": {span: f"{c.name} ({c.cc}/{c.fcode}, {c.lat:.3f}, {c.lon:.3f})"
                   for span, c in picked.items()},
        "look_in": look_in,
        "reason": reason,
        "seconds": time.perf_counter() - t,
    })
    return picked, look_in, reason


def _t_ask_historical(judge, label, heading, targets, resolved, cues,
                      collector, date, collection):
    t = time.perf_counter()
    mods, country_hint, reason = _ask_historical(
        judge, label, heading, targets, resolved, cues, collector, date, collection,
    )
    T.recoveries.append({
        "kind": "historical-v1",
        "cues": cues,
        "targets": list(targets),
        "resolved": resolved,
        "mods": [
            {
                "span": m.span,
                "modern": list(m.modern),
                "country": m.country,
                "kind": m.kind,
                "confidence": m.confidence,
            }
            for m in mods
        ],
        "reason": reason,
        "seconds": time.perf_counter() - t,
    })
    return mods, country_hint, reason


L.retrieve, L.choose = _t_retrieve, _t_choose
J.Judge.ask_locality = _t_ask_locality
D._ask_damaged = _t_ask_damaged
H._ask_historical = _t_ask_historical


def run(label: str, parser: Parser, locator: L.Locator, collection=None, collector="",
        date=""):
    global T
    T = Trace()
    t = time.perf_counter()
    parse = parser.parse(label)
    T.seconds["parse"] = time.perf_counter() - t
    raw = parser.cache.get(parser.cache.key(parser.prompt, parser.endpoint.model,
                                            label.strip()))
    t = time.perf_counter()
    geo = locator.locate(parse, collection=collection, collector=collector, date=date)
    T.seconds["locate"] = time.perf_counter() - t
    return parse, geo, raw, T


# ----------------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------------


def e(x) -> str:
    return html.escape("" if x is None else str(x))


def num(x, fmt="{:+.3f}") -> str:
    if x is None:
        return ""
    return "0" if abs(x) < 5e-4 and "+" in fmt else fmt.format(x)


PICK, PLAIN = ' class="pick"', "\x00"       # a row's optional first item: its mark


def table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    if not rows:
        return '<p class="muted">none</p>'
    h = "".join(f"<th>{e(x)}</th>" for x in head)
    body = ""
    for r in rows:
        mark = r[0] if r and r[0] in (PICK, PLAIN) else None
        cells = r[1:] if mark is not None else r
        body += (f"<tr{mark if mark == PICK else ''}>"
                 + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{h}</tr></thead>' \
           f"<tbody>{body}</tbody></table></div>"


def chips(items, empty="none") -> str:
    items = list(items)
    if not items:
        return f'<span class="muted">{empty}</span>'
    return " ".join(f'<span class="chip">{e(x)}</span>' for x in items)


def _source_link(c) -> tuple[str | None, str]:
    """(url, short badge label) for GeoNames, OSM, Overture or Wikidata."""
    if c.source == "geonames" and c.geonameid > 0:
        return f"https://www.geonames.org/{c.geonameid}", ""
    if c.source == "osm" and c.source_id.startswith("osm:"):
        return f"https://www.openstreetmap.org/{c.source_id[4:]}", "OSM"
    if c.source == "wikidata" and c.source_id.startswith("wd:"):
        return f"https://www.wikidata.org/wiki/{c.source_id[3:]}", "Wikidata"
    if c.source == "overture":
        return None, "Overture"
    return None, c.source


def cand_name(c) -> str:
    if c is None:
        return '<span class="none">none</span>'
    url, tag = _source_link(c)
    label = (f'<a href="{e(url)}" target="_blank">{e(c.name)}</a>'
             if url else f"<b>{e(c.name)}</b>")
    badge = f' <span class="src src-{e(c.source)}">{e(tag)}</span>' if tag else ""
    poly = (f' <span class="src src-poly">bbox {c.extent_km:.1f} km</span>'
            if has_polygon(c) and c.extent_km else "")
    kind = feature_label(c)
    a1, a2, _ = J.candidate_admin(c)
    return (f"{label}{badge}{poly}"
            f' <span class="muted">{e(kind)} ({e(c.fcode)}) · '
            f'{e(c.cc)}/{e(a1)}/{e(a2)}</span>')


def breakdown(c, rank: int, elevation) -> dict:
    """`choose.unary`'s total, split into its terms (separating penalties from elevation)."""
    weak = c.method in C.WEAK
    pen = 0.0
    if c.alias:
        pen -= C.ALIAS_PENALTY
    if c.fit == 1 and c.fcode in ("PRK", "RESN", "RESF"):
        pen -= C.UNREQUESTED_PARK_PENALTY
    if c.fcode == "BCH" and (c.fit == 1 or c.method == "core"):
        pen -= C.UNREQUESTED_BEACH_PENALTY
    if c.fit == 1 and c.fclass == "S":
        pen -= C.UNREQUESTED_SPOT_PENALTY
    parts = {"match": C.MATCH[c.method], "edits": -C.edit_penalty(c),
             "context": C.CONTEXT.get(c.context, 0.0)
             + (C.CONTEXT[4] if c.context == 4 and weak else 0.0),
             "kind": C.FIT.get(c.fit, 0.0) + pen, "rank": -C.RANK_STEP * rank}
    total = C.unary(c, rank, elevation)
    parts["elevation"] = total - sum(parts.values())
    parts["total"] = total
    return parts


def section(n: str, title: str, body: str, sub: str = "") -> str:
    badge = f'<span class="n">{e(n)}</span>' if n else ""
    return (f'<section><h2>{badge}{e(title)}</h2>'
            + (f'<p class="sub">{sub}</p>' if sub else "") + body + "</section>")


def render_parse(parse, raw, seconds) -> str:
    meta = (f"<dl><dt>model</dt><dd>{e(parse.model)}</dd><dt>prompt</dt><dd>{e(parse.prompt)}"
            f"</dd><dt>time</dt><dd>{seconds:.1f} s"
            f"{' (cached reply)' if parse.cached else ''}</dd>"
            f"<dt>transcription risk</dt><dd>{e(parse.transcription_risk or '—')}</dd></dl>")
    if parse.error:
        meta += f'<p class="bad">error: {e(parse.error)}</p>'
    places = table(["span on the label", "lookup query", "reading", "doubtful"],
                   [[f"<code>{e(p.text)}</code>", f"<b>{e(p.query)}</b>", e(p.reading),
                     "yes" if p.doubtful else ""] for p in parse.places])
    elev = table(["span", "min", "max", "unit", "qualifier"],
                 [[f"<code>{e(x.text)}</code>", e(x.min), e(x.max), e(x.unit or '(none)'),
                   e(x.qualifier)] for x in parse.elevations])
    rel = table(["span", "kind", "subject", "anchors", "distance", "direction"],
                [[f"<code>{e(r.text)}</code>", f"<b>{e(r.kind)}</b>", e(r.subject),
                  chips(r.anchors), e(f"{r.distance} {r.unit}" if r.distance is not None
                                      else ""), e(r.direction)] for r in parse.relations])
    other = (f"<dl><dt>heading</dt><dd>{chips(parse.heading)}</dd>"
             f"<dt>origins</dt><dd>{chips(parse.origins)}</dd>"
             f"<dt>habitat</dt><dd>{chips(parse.habitat)}</dd>"
             f"<dt>unresolved</dt><dd>{chips(parse.unresolved)}</dd></dl>")
    dropped = ("<h3>Refused by the validator</h3><ul>"
               + "".join(f"<li>{e(d)}</li>" for d in parse.dropped) + "</ul>"
               if parse.dropped else "<h3>Refused by the validator</h3>"
               '<p class="muted">nothing</p>')
    pretty = raw
    try:
        pretty = json.dumps(_client.parse_reply(raw), ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001 - show the reply as it came
        pass
    rawb = (f"<details><summary>the model's raw reply</summary><pre>{e(pretty)}</pre></details>"
            if raw else "")
    return section("1", "Parse (block 1, Gemma)", meta + "<h3>Places</h3>" + places
                   + "<h3>Relations</h3>" + rel + "<h3>Elevations</h3>" + elev + other
                   + dropped + rawb,
                   "The label goes to the model as written; every span must be in the label "
                   "and every query the same name written out or mended by a letter or two.")


def render_hints(parse, collection) -> str:
    h = Hints(heading=parse.heading, label=parse.label, collection=collection)
    langs, conf = language_countries(h.locality)
    fmt = lambda d: chips(f"{k} {v:.2f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))  # noqa: E731
    body = (f"<dl><dt>language</dt><dd>{chips(langs)} "
            f"<span class='muted'>confidence {conf:.2f}</span></dd>"
            f"<dt>strong votes</dt><dd>{fmt(h.strong())}</dd>"
            f"<dt>weak votes</dt><dd>{fmt(h.weak())}</dd>"
            f"<dt>collection</dt><dd>{e(collection or '—')}</dd></dl>")
    return section("2", "Hints", body, "Strong votes count like one of the label's places "
                   "(a title naming a country, a language detected at 0.7 or more); weak "
                   "votes only break ties (a borderline language, the collection's mix).")


def render_candidates(parse, tr: Trace, geo) -> str:
    title_hdr = ("Candidates (block 2, GeoNames + Italy OSM/Wikidata)"
                 if italy.available() else "Candidates (block 2, GeoNames)")
    if not tr.retrieves:
        return section("3", title_hdr, '<p class="muted">not run</p>')
    chosen = {id(c) for _, c in geo.places if c is not None}
    out = []
    for rv in tr.retrieves:
        title = (f"Re-search inside {rv['country']}, asked by the judge" if rv["country"]
                 else "Lookup")
        out.append(f"<h3>{e(title)} <span class='muted'>{rv['seconds']:.2f} s</span></h3>")
        for i, (query, text) in enumerate(rv["places"]):
            cands = rv["result"].get(query, [])
            if rv["country"] and not cands:
                continue
            rows = []
            for r, c in enumerate(cands, 1):
                cls = PICK if id(c) in chosen else PLAIN
                ext = (f"<b>bbox {c.extent_km:.1f} km</b>" if has_polygon(c) and c.extent_km
                       else f"<span class='muted'>{size_km(c):.1f} km</span>")
                ed = (f"{c.edits} <span class='muted'>(ocr {c.ocr_cost:.2f})</span>"
                      if c.ocr_cost > 0 else e(c.edits or ""))
                rows.append([cls, str(r), cand_name(c),
                             e(c.matched) if c.matched != c.name else "",
                             f"<b>{e(c.method)}</b>", ed,
                             e(CONTEXT.get(c.context, c.context)), e(FIT.get(c.fit, c.fit)),
                             num(c.km, "{:.0f} km"), ext, e(c.elevation),
                             "alias" if c.alias else "",
                             f"{c.lat:.4f}, {c.lon:.4f}"])
            dot = f'<span class="dot" style="background:{COLOURS[i % len(COLOURS)]}"></span>'
            lbl_text = text or query
            h_tag = ' <span class="chip">heading anchor</span>' if lbl_text in geo.heading_places else ""
            out.append(f"<h4>{dot}<code>{e(lbl_text)}</code> → query <b>{e(query)}</b>"
                       f"{h_tag} <span class='muted'>{len(cands)} candidates</span></h4>")
            out.append(table(["#", "Candidate", "matched name", "method", "edits",
                              "context", "feature word", "to other places", "extent", "elev.",
                              "", "lat, lon"], rows))
    return section("3", title_hdr, "".join(out),
                   "Ranked by context, then how the name was found, then distance to the "
                   "label's other places, edits, class fit, main name before alias, kind of "
                   "place. Never by population. Italy candidates also draw from local OSM, "
                   "Overture and Wikidata with bbox extents; foreign countries stay on "
                   "GeoNames only. Highlighted: the row the answer used.")


def _place_labels(parse, cc: dict, n_cols: int) -> list[str]:
    pts = cc.get("place_texts") or []
    if len(pts) == n_cols:
        return pts
    base = [p.text for p in parse.places]
    if len(base) == n_cols:
        return base
    return [base[i] if i < len(base) else f"place {i + 1}" for i in range(n_cols)]


def describe_fixed(labels: list[str], fixed) -> str:
    if not fixed:
        return "initial choice"
    return "re-choice with " + ", ".join(
        f"'{labels[i] if i < len(labels) else i}' pinned to " + ("none" if c is None else c.name)
        for i, c in fixed.items())


def render_choose(parse, tr: Trace) -> str:
    if not tr.chooses:
        return section("4", "Choose (block 3)", '<p class="muted">not run</p>')
    out = []
    first = tr.chooses[0]
    ch = first["choice"]
    labels0 = _place_labels(parse, first, len(ch.options))
    ks = C._options_per_place([len(cs) for cs in ch.options])
    elev_note = (f" Scoring elevation: <b>{first['elevation']:.0f} m</b>."
                 if first["elevation"] is not None
                 else " Scoring elevation: <i>none (absent or implausible span)</i>.")
    out.append("<h3>What each place offers</h3><p class='sub'>Score of each reading on its "
               f"own (<code>choose.unary</code>). <b>none</b> is worth {C.NONE}. "
               f"A town and its own municipality count as one reading.{elev_note}</p>")
    for i, (lbl, cs, k) in enumerate(zip(labels0, ch.options, ks, strict=True)):
        rows = []
        for r, c in enumerate(cs[:k]):
            b = breakdown(c, r, first["elevation"])
            cls = PICK if b["total"] > C.NONE else PLAIN
            rows.append([cls, cand_name(c), e(c.method), num(b["match"], "{:.2f}"),
                         num(b["edits"]), num(b["context"]), num(b["kind"]), num(b["rank"]),
                         num(b["elevation"]), f"<b>{b['total']:.3f}</b>"])
        rows.append([PLAIN, '<span class="none">none</span>', "", "", "", "", "", "", "",
                     f"<b>{C.NONE:.3f}</b>"])
        dot = f'<span class="dot" style="background:{COLOURS[i % len(COLOURS)]}"></span>'
        out.append(f"<h4>{dot}<code>{e(lbl)}</code></h4>")
        out.append(table(["reading", "method", "match", "edits", "context", "kind", "rank",
                          "elevation", "alone"], rows, "num"))

    for n, cc in enumerate(tr.chooses):
        ch = cc["choice"]
        labels = _place_labels(parse, cc, len(ch.options))
        head = describe_fixed(labels, cc["fixed"])
        out.append(f"<h3>{'Combinations' if n == 0 else 'Again'}: {e(head)}</h3>")
        rows = []
        for j, combo in enumerate(ch.ranked):
            site = combo.site()
            cells = []
            for c, part in zip(combo.chosen, combo.parts, strict=True):
                name = '<span class="none">none</span>' if c is None else e(c.name)
                cells.append(f"{name} <span class='muted'>{part:+.2f}</span>")
            rows.append([PICK if j == 0 else PLAIN,
                         "best" if j == 0 else ("runner-up" if j == 1 else str(j + 1)),
                         e(site.name if site else "—"), *cells, f"<b>{combo.score:.3f}</b>"])
        out.append(table(["", "site", *labels, "total"], rows))
        margin = ch.margin
        if margin is not None:
            verdict = ('<span class="bad">close call → judge</span>' if ch.close
                       else "not close")
            out.append(f"<p>Margin to the best combination with its site more than "
                       f"{C.ELSEWHERE_KM:.0f} km away: <b>{margin:.3f}</b> "
                       f"(close below {C.CLOSE_MARGIN}) — {verdict}</p>")
        if n == 0 and ch.best:
            out.append(render_pairs(labels, ch.best))
    return section("4", "Choose (block 3)", "".join(out),
                   "Each place takes one reading or none; a combination scores each chosen "
                   "reading alone plus its mean agreement with the other chosen places. "
                   "One row per distinct site (more than 10 km apart).")


def render_pairs(labels: list[str], combo) -> str:
    picked = [(t, c) for t, c in zip(labels, combo.chosen, strict=True)
              if c is not None]
    if len(picked) < 2:
        return ""
    head = ["", *[t for t, _ in picked]]
    rows = []
    for ta, a in picked:
        cells = []
        for _, b in picked:
            if a is b:
                cells.append(f"<span class='muted'>size {size_km(a):.1f} km</span>")
            else:
                cells.append(f"{C.pair(a, b):+.2f} <span class='muted'>"
                             f"{km_between(a.lat, a.lon, b.lat, b.lon):.1f} km</span>")
        rows.append([f"<b>{e(ta)}</b> <span class='muted'>{e(a.name)}</span>", *cells])
    return ("<h4>Coherence inside the best combination</h4><p class='sub'>+0.2 together "
            "(a unit holding the place, or fine places within 25 km plus half their sizes), "
            "down to −0.8 far apart.</p>" + table(head, rows))


def render_judge(parse, tr: Trace, geo) -> str:
    if not tr.judges:
        why = ("the final-locality margin was not close" if geo.margin is not None
               else "only one final locality was possible")
        return section("5", "Judge (Gemma)", f'<p class="muted">not asked: {e(why)}, and no '
                       "lone uncorroborated spelling carried the site.</p>")
    out = []
    for j in tr.judges:
        v = j["verdict"]
        if v.choice is None:
            choice = '<span class="none">none</span>'
        elif isinstance(v.choice, J.LocalityOption):
            choice = (f"<b>{e(v.choice.summary)}</b> "
                      f"({e(v.choice.country)}, ±{v.choice.radius_km:.1f} km)")
        else:
            choice = cand_name(v.choice)
        out.append(f"<h3>About <code>{e(j['place'])}</code> "
                   f"<span class='muted'>{j['seconds']:.1f} s</span></h3>"
                   f"<details open><summary>candidate localities shown</summary>"
                   f"<pre>{e(j['shown'])}</pre></details>"
                   f"<dl><dt>answer</dt><dd>{choice}</dd>"
                   f"<dt>confidence</dt><dd>{e(v.confidence)}</dd>"
                   f"<dt>reason</dt><dd>{e(v.reason)}</dd>"
                   + (f"<dt>searched again in</dt><dd>{e(v.looked_in)}</dd>" if v.looked_in
                      else "") + "</dl>")
    notes = [r for r in geo.remarks if r.startswith(("set aside", "judge"))]
    if notes:
        out.append("<h3>What followed</h3><ul>" + "".join(f"<li>{e(r)}</li>" for r in notes)
                   + "</ul>")
    return section("5", "Judge (Gemma)", "".join(out),
                   "Asked on a close call between distinct final localities, or on a lone "
                   "uncorroborated spelling. Picks a numbered locality or none.")


def render_recoveries(tr: Trace, geo) -> str:
    if not tr.recoveries and geo.path == "standard":
        return section("6", "Recovery Paths (Path 2 damaged / Path 3 historical)",
                       '<p class="muted">not triggered: standard path handled this label.</p>')
    out = []
    for rec in tr.recoveries:
        if rec["kind"] == "damaged-v1":
            picks_html = (
                "<ul>" + "".join(
                    f"<li><code>{e(sp)}</code> → <b>{e(val)}</b></li>"
                    for sp, val in rec["picked"].items()
                ) + "</ul>"
                if rec["picked"] else '<span class="none">none (declined)</span>'
            )
            out.append(
                f"<h3>Path 2: <code>damaged-v1</code> "
                f"<span class='muted'>{rec['seconds']:.1f} s</span></h3>"
                f"<dl><dt>already resolved</dt><dd>{e(rec['resolved'])}</dd>"
                f"<dt>picked</dt><dd>{picks_html}</dd>"
                f"<dt>reason</dt><dd>{e(rec['reason'])}</dd>"
                + (f"<dt>look_in retry</dt><dd>{e(rec['look_in'])}</dd>"
                   if rec["look_in"] else "")
                + "</dl>"
                f"<details open><summary>wide OCR neighbors shown</summary>"
                f"<pre>{e(rec['shown'])}</pre></details>"
            )
        else:
            mod_rows = [
                [f"<code>{e(m['span'])}</code>", chips(m["modern"]),
                 e(m["country"] or "—"), e(m["kind"]), e(m["confidence"])]
                for m in rec["mods"]
            ]
            out.append(
                f"<h3>Path 3: <code>historical-v1</code> "
                f"<span class='muted'>{rec['seconds']:.1f} s</span></h3>"
                f"<dl><dt>detected cues</dt><dd>{e(rec['cues'])}</dd>"
                f"<dt>targets</dt><dd>{chips(rec['targets'])}</dd>"
                f"<dt>already resolved</dt><dd>{e(rec['resolved'])}</dd>"
                f"<dt>reason</dt><dd>{e(rec['reason'])}</dd></dl>"
                "<h4>Proposed modernizations</h4>"
                + table(["original span", "modern query candidates", "country", "kind",
                         "confidence"], mod_rows)
            )
    if geo.modernizations:
        rows = [[f"<code>{e(k)}</code>", f"<b>{e(mod)}</b>", e(kind)]
                for k, (mod, kind) in geo.modernizations.items()]
        out.append("<h4>Committed grounded modernizations</h4>"
                   + table(["original span", "matched modern query", "kind"], rows))
    return section("6", "Recovery Paths (Path 2 damaged / Path 3 historical)", "".join(out),
                   "Gated downstream recovery: Path 2 (`damaged-v1`) runs wide OCR-neighbor "
                   "selection on damaged labels (`*`/`!`); Path 3 (`historical-v1`) proposes "
                   "modern queries for Latin/historical toponyms, grounded strictly via exact/"
                   "core gazetteer lookup. Both always route to review.")


def render_point(geo, tr: Trace) -> str:
    p = geo.point
    aside = [r for r in geo.remarks if r.startswith("set aside")]
    pre = ("<ul>" + "".join(f"<li>{e(r)}</li>" for r in aside) + "</ul>") if aside else ""
    if p is None:
        return section("7", "Point", pre + '<p class="muted">no point</p>')
    lo, hi = geo.elevation
    parts = table(["part", "km"], [[e(k), f"{v:.2f}"] for k, v in p.parts.items()]
                  + [["<b>radius</b>", f"<b>{p.radius_km:.2f}</b>"]], "num")
    cc_desc = (f"{e(geo.country)} — foreign (GeoNames only)" if geo.foreign
               else (f"{e(geo.country)} (Italy)" if geo.country else "—"))
    span_for = {id(c): t for t, c in geo.places if c is not None}
    from_lines = [f"<code>{e(span_for.get(id(c), '?'))}</code> → {cand_name(c)}" for c in p.on]
    matched_rows = [
        [PICK if c in p.on else PLAIN, f"<code>{e(t)}</code>",
         cand_name(c) if c is not None else '<span class="none">not found</span>',
         e(c.method) if c is not None else ""]
        for t, c in geo.places
    ]
    elev_str = "" if lo is None else f"{lo:g}–{hi:g} m"
    if geo.elevation_unit_missing:
        elev_str += " (unit assumed metric)"
    body = (pre + f"<dl><dt>how</dt><dd><b>{e(p.how)}</b></dd>"
            f"<dt>country</dt><dd>{cc_desc}</dd>"
            f"<dt>from</dt><dd>{'<br>'.join(from_lines)}</dd>"
            f"<dt>point</dt><dd>{p.lat:.5f}, {p.lon:.5f}</dd>"
            f"<dt>elevation</dt><dd>{e(elev_str)}</dd></dl>"
            "<h4>Label spans → gazetteer features</h4>"
            + table(["label span", "matched gazetteer feature", "method"], matched_rows)
            + "<h4>Radius (point-radius sum)</h4>" + parts
            + ("<ul>" + "".join(f"<li>{e(n)}</li>" for n in p.notes) + "</ul>"
               if p.notes else ""))
    return section("7", "Point", body, "From the chosen gazetteer rows only: Italy uses OSM / "
                   "Overture bounding-box extents where available; foreign countries stay on "
                   "GeoNames only.")


def render_route(geo) -> str:
    badge = (f' <span class="chip foreign">foreign ({e(geo.country)}): GeoNames only</span>'
             if geo.foreign else (f' <span class="chip">{e(geo.country)}</span>'
                                  if geo.country else ""))
    conf_tag = f' <span class="chip">confidence: <b>{e(geo.confidence)}</b></span>'
    prio_tag = (f' <span class="chip">priority: <b>{e(geo.review_priority)}</b></span>'
                if geo.review_priority else "")
    path_tag = f' <span class="chip">path: <b>{e(geo.path)}</b></span>'
    pathway_html = (f"<p><b>Pathway:</b> {chips(geo.pathway)}</p>" if geo.pathway else "")
    conf_reason = (f"<p><b>Confidence reason:</b> {e(geo.confidence_reason)}</p>"
                   if geo.confidence_reason else "")
    conflicts = ("<h4>Discarded spatial conflicts</h4><ul>"
                 + "".join(f"<li>{e(c)}</li>" for c in geo.discarded_conflicts) + "</ul>"
                 if geo.discarded_conflicts else "")
    body = (f'<p><span class="status {e(geo.status)}">{e(geo.status)}</span>'
            f'{conf_tag}{prio_tag}{path_tag}{badge}</p>'
            + pathway_html + conf_reason
            + "<h4>Reasons</h4>" + ("<ul>" + "".join(f"<li>{e(r)}</li>" for r in geo.reasons)
                                    + "</ul>" if geo.reasons else
                                    '<p class="muted">none: nothing sent it to review</p>')
            + conflicts
            + "<h4>Remarks</h4><ul>" + "".join(f"<li>{e(r)}</li>" for r in geo.remarks)
            + "</ul>")
    return section("8", "Route", body, "Abstain when nothing matches, on unanchored multi-region "
                   "vague ties, or on unconfirmed foreign guesses. Recovery paths (`damaged` and "
                   "`historical`) always route to review with explicit provenance.")


def render_dwc(geo) -> str:
    rows = [[f"<code>{e(k)}</code>", e(v)] for k, v in geo.to_dwc().items()]
    return section("9", "Darwin Core", table(["field", "value"], rows))


def map_data(parse, tr: Trace, geo) -> dict:
    marks = []
    chosen = {id(c) for _, c in geo.places if c is not None}
    if tr.chooses:
        first = tr.chooses[0]
        labels = _place_labels(parse, first, len(first["choice"].options))
        for i, cs in enumerate(first["choice"].options):
            for c in cs[:C.MAX_OPTIONS]:
                marks.append({"lat": c.lat, "lon": c.lon, "chosen": id(c) in chosen,
                              "colour": COLOURS[i % len(COLOURS)],
                              "text": f"'{labels[i]}' → {c.name} "
                                      f"({feature_label(c)}, {c.fcode}, {c.cc}, {c.source}) "
                                      f"{c.method}"})
    for t, c in geo.places:
        if c is not None and not any(m["chosen"] and m["lat"] == c.lat for m in marks):
            marks.append({"lat": c.lat, "lon": c.lon, "chosen": True, "colour": "#000",
                          "text": f"'{t}' → {c.name} ({feature_label(c)}, {c.fcode}, {c.source})"})
    point = None if geo.lat is None else {"lat": geo.lat, "lon": geo.lon,
                                          "r": geo.radius_m or 0}
    boxes = [{"name": c.name, "source": c.extent_source or c.source_id or c.source,
              "extent_km": round(c.extent_km, 1) if c.extent_km else None,
              "bbox": list(c.bbox)}
             for _, c in geo.places if c is not None and c.cc == "IT" and c.bbox is not None]
    return {"marks": marks, "point": point, "boxes": boxes}


CSS = """
:root{--bg:#fbfbfa;--card:#fff;--ink:#1d2125;--muted:#6b7177;--line:#e3e5e8;--pick:#eaf3ea;
--chip:#eef0f3;--accent:#2a6fdb;--bad:#b3261e;--ok:#1f7a45;--warn:#a35d00;--code:#f3f4f6}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#15171a;--card:#1d2024;
--ink:#e6e8ea;--muted:#9aa1a8;--line:#30343a;--pick:#1f3326;--chip:#2a2e34;--accent:#6ea2ff;
--bad:#ff8a80;--ok:#6fd39a;--warn:#f3b25b;--code:#25292e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 16px 60px}
header h1{font-size:15px;color:var(--muted);font-weight:600;margin:0 0 6px}
.label{font-size:20px;font-family:Georgia,serif;margin:0 0 12px}
.summary{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 16px;margin:14px 0}
h2{font-size:17px;margin:0 0 4px;display:flex;align-items:center;gap:10px}
.n{display:inline-grid;place-items:center;width:24px;height:24px;border-radius:50%;
background:var(--accent);color:#fff;font-size:13px}
h3{font-size:14px;margin:16px 0 6px}h4{font-size:13px;margin:12px 0 4px}
.sub{color:var(--muted);margin:0 0 8px;font-size:13px}.muted{color:var(--muted)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{border-bottom:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;white-space:nowrap}
table.num td:not(:first-child){font-variant-numeric:tabular-nums}
tr.pick td{background:var(--pick)}code,pre{background:var(--code);border-radius:4px}
code{padding:0 4px}pre{padding:10px;overflow-x:auto;font-size:12px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:3px 14px;margin:8px 0}
dt{color:var(--muted)}dd{margin:0}.chip{background:var(--chip);border-radius:10px;
padding:1px 8px;display:inline-block;margin:1px 0}.none{color:var(--muted);font-style:italic}
.bad{color:var(--bad)}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;
margin-right:6px}a{color:var(--accent);text-decoration:none}
.status{padding:2px 10px;border-radius:12px;font-weight:600;color:#fff}
.status.accepted{background:var(--ok)}.status.review{background:var(--warn)}
.status.abstained{background:var(--bad)}#map{height:380px;border-radius:8px;margin-top:8px}
.src{font-size:11px;font-weight:600;padding:0 6px;border-radius:8px;display:inline-block;
vertical-align:middle}
.src-osm{background:#dff3e4;color:#145a32}.src-wikidata{background:#e4eafd;color:#1f3b8c}
.src-overture{background:#fdebd0;color:#7e4a00}.src-poly{background:#e8f1fb;color:#1b4f72}
.chip.foreign{background:#fdebd0;color:#7e4a00;font-weight:600}
.examples{display:flex;flex-wrap:wrap;gap:6px;margin:-6px 0 14px;align-items:center}
.examples a{font-size:12px;background:var(--chip);color:var(--ink);padding:3px 9px;
border-radius:12px;border:1px solid var(--line)}
.examples a:hover{border-color:var(--accent);color:var(--accent)}
form{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px}form input{padding:6px 8px;
border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
form input[name=label]{flex:1 1 420px}form button{padding:6px 14px;border-radius:6px;
border:0;background:var(--accent);color:#fff;font-weight:600;cursor:pointer}
"""

EXAMPLES = [
    ("Multi-place relation (IT)",
     "Lungo il sentiero fra Cortona e Montepulciano, bosco misto, m 450."),
    ("Polygon bbox (IT)", "Lago di Bolsena, sponde sabbiose."),
    ("Latin / historical (Path 3)", "In pascuis montanis prope Patavii, Veneto."),
    ("Damaged text (Path 2)", "Appennino Umbro, Monte Sub!sio*, pascoli, 1100 m."),
    ("Vague unanchored (abstain)", "Luoghi ombrosi presso Stazione Centrale, q. 600."),
    ("Foreign Alpine (CH)", "M.te Generoso (a. 1738 m), Alpi Lepontine."),
]


def form_html(label="", collection="", collector="", date="") -> str:
    from urllib.parse import urlencode

    pills = "".join(
        f'<a href="/?{urlencode({"label": txt})}">{e(name)}</a>' for name, txt in EXAMPLES
    )
    idx_note = ("Italy OSM/Wikidata index active" if italy.available()
                else "GeoNames only (run `uv run italy-index --build` for Italy OSM/Wikidata)")
    return (f'<form method="get" action="/"><input name="label" placeholder="locality label" '
            f'value="{e(label)}" required><input name="collection" placeholder="collection" '
            f'value="{e(collection)}" size="8"><input name="collector" placeholder="collector"'
            f' value="{e(collector)}" size="14"><input name="date" placeholder="date" '
            f'value="{e(date)}" size="8"><button>Trace</button></form>'
            f'<div class="examples"><span class="muted">Try:</span>{pills}'
            f'<span class="muted" style="margin-left:auto">{e(idx_note)}</span></div>')


def page(parse, geo, raw, tr: Trace, collection=None, collector="", date="",
         form: str = "") -> str:
    point = (f"{geo.lat:.5f}, {geo.lon:.5f} ± {geo.radius_m} m" if geo.lat is not None
             else "no point")
    foreign_tag = (f"<span class='chip foreign'>foreign ({e(geo.country)}) · GeoNames only</span>"
                   if geo.foreign else (f"<span class='chip'>{e(geo.country)}</span>"
                                        if geo.country else ""))
    path_cls = "chip foreign" if geo.path in ("damaged_recovery", "historical_recovery") else "chip"
    path_tag = f"<span class='{path_cls}'>path: {e(geo.path)}</span>"
    conf_tag = f"<span class='chip'>conf: <b>{e(geo.confidence)}</b></span>"
    summary = (f'<div class="summary"><span class="status {e(geo.status)}">{e(geo.status)}'
               f"</span>{conf_tag}{path_tag}{foreign_tag}<b>{e(point)}</b><span class='muted'>parse "
               f"{tr.seconds.get('parse', 0):.1f} s · locate {tr.seconds.get('locate', 0):.1f}"
               f" s · {datetime.now():%Y-%m-%d %H:%M}</span></div>")
    pathway_bar = (f"<p style='margin:6px 0 0'><span class='muted'>pathway:</span> "
                   f"{chips(geo.pathway)}</p>" if geo.pathway else "")
    ctx = " · ".join(x for x in (collection and f"collection {collection}",
                                 collector and f"collector {collector}",
                                 date and f"date {date}") if x)
    body = (form + f"<header><h1>georef trace (prompt={e(parse.prompt or 'v6')})</h1>"
            f"<p class='label'>{e(parse.label)}</p>"
            + (f"<p class='muted'>{e(ctx)}</p>" if ctx else "") + summary + pathway_bar
            + "</header>"
            + section("", "Map", '<div id="map"></div>', "Coloured dots: each place's "
                      "offered readings; ringed: chosen; dashed blue box: Italy OSM/Overture "
                      "bounding box; shaded red circle: the point and uncertainty radius.")
            + render_parse(parse, raw, tr.seconds.get("parse", 0))
            + render_hints(parse, collection) + render_candidates(parse, tr, geo)
            + render_choose(parse, tr) + render_judge(parse, tr, geo)
            + render_recoveries(tr, geo) + render_point(geo, tr)
            + render_route(geo) + render_dwc(geo))
    data = json.dumps(map_data(parse, tr, geo))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>georef trace</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>{CSS}</style></head><body><main>{body}</main>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
const D = {data};
try {{
  const m = L.map('map'); const pts = [];
  L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',
    {{maxZoom: 18, attribution: '&copy; OpenStreetMap contributors'}}).addTo(m);
  // Non-interactive overlays first so boxes and the radius circle never block points.
  for (const bx of (D.boxes || [])) {{
    const [y0, x0, y1, x1] = bx.bbox;
    L.rectangle([[y0, x0], [y1, x1]], {{color: '#2a6fdb', weight: 1.5, dashArray: '5,4',
      fillOpacity: .06, interactive: false}}).addTo(m);
    pts.push([y0, x0], [y1, x1]);
  }}
  if (D.point) {{
    L.circle([D.point.lat, D.point.lon], {{radius: D.point.r, color: '#d1495b',
      weight: 2, fillOpacity: .12, interactive: false}}).addTo(m);
  }}
  // Draw big chosen rings underneath and small candidate dots on top so every small dot
  // remains hoverable and clickable even when sharing coordinates with a chosen point.
  const chosenMarks = D.marks.filter(k => k.chosen);
  const otherMarks = D.marks.filter(k => !k.chosen);
  for (const k of chosenMarks) {{
    L.circleMarker([k.lat, k.lon], {{radius: 9, color: '#000', weight: 3,
      fillColor: k.colour, fillOpacity: .35}}).bindTooltip(k.text).bindPopup(k.text).addTo(m);
    pts.push([k.lat, k.lon]);
  }}
  for (const k of otherMarks) {{
    L.circleMarker([k.lat, k.lon], {{radius: 4.5, color: k.colour, weight: 1.2,
      fillColor: k.colour, fillOpacity: .9}}).bindTooltip(k.text).bindPopup(k.text).addTo(m);
  }}
  if (D.point) {{
    L.marker([D.point.lat, D.point.lon], {{interactive: false, zIndexOffset: -500}}).addTo(m);
    const b = L.latLng(D.point.lat, D.point.lon).toBounds(2 * Math.max(D.point.r, 500));
    for (const q of pts) b.extend(q);
    m.fitBounds(b.pad(0.2));
  }} else if (pts.length) m.fitBounds(pts, {{padding: [40, 40], maxZoom: 11}});
  else if (D.marks.length) m.fitBounds(D.marks.map(k => [k.lat, k.lon]), {{padding: [20, 20]}});
  else m.setView([42, 12], 4);
}} catch (err) {{ document.getElementById('map').textContent = 'map unavailable: ' + err; }}
</script></body></html>"""


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------


def make(model=None, use_judge=True, prompt_version="v6"):
    ep = _client.endpoint(model)
    _server.ensure_mlx_server(ep, max_prompt_cache_size=_server.DEFAULT_STAGE2_CACHE_SIZE)
    return (Parser(ep, prompt_version=prompt_version, cache=CACHE / "parse.jsonl"),
            L.Locator(ep, cache=CACHE / "judge.jsonl", use_judge=use_judge))


def serve(port: int, model, use_judge: bool, prompt_version: str = "v6") -> None:
    parser, locator = make(model, use_judge, prompt_version=prompt_version)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            label = q.get("label", "").strip()
            args = (q.get("collection") or None, q.get("collector", ""), q.get("date", ""))
            form = form_html(label, *(a or "" for a in args))
            if not label:
                text = (f"<!doctype html><meta charset=utf-8><title>georef trace</title>"
                        f"<style>{CSS}</style><main>{form}<p class='muted'>Type a locality "
                        "label and press Trace.</p></main>")
            else:
                try:
                    parse, geo, raw, tr = run(label, parser, locator, *args)
                    text = page(parse, geo, raw, tr, *args, form=form)
                except Exception as exc:  # noqa: BLE001 - show it in the page
                    text = (f"<!doctype html><meta charset=utf-8><style>{CSS}</style><main>"
                            f"{form}<pre class='bad'>{e(repr(exc))}</pre></main>")
            data = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    print(f"georef trace at http://localhost:{port}  (Ctrl-C to stop)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("label", nargs="*")
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", default="v6", help="Parser prompt version (default: v6)")
    ap.add_argument("--collection", default=None)
    ap.add_argument("--collector", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="the HTML file to write")
    ap.add_argument("--serve", action="store_true", help="a form in the browser instead")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    if args.serve:
        serve(args.port, args.model, not args.no_judge, prompt_version=args.prompt)
        return 0
    if not args.label:
        ap.error("give a label, or --serve")
    label = " ".join(args.label)
    parser, locator = make(args.model, not args.no_judge, prompt_version=args.prompt)
    parse, geo, raw, tr = run(label, parser, locator, args.collection, args.collector,
                              args.date)
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower())[:50].strip("-") or "label"
    out = args.out or OUT / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(parse, geo, raw, tr, args.collection, args.collector, args.date),
                   encoding="utf-8")
    print(f"{geo.status}: " + (f"{geo.lat:.5f}, {geo.lon:.5f} ± {geo.radius_m} m"
                               if geo.lat is not None else "no point"))
    print(out)
    if not args.no_open:
        subprocess.run(["open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
