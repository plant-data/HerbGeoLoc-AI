"""From whatever JSON the model returned to a `Parse` whose every span is in the label.

The model is asked for a schema, but a local server does not enforce it, so this is
forgiving about packaging (a bare string for a place, a missing key, a stray type) and
strict about content: a span that is not in the label, a number that is not in its span
or a query that names another place is refused, and every refusal is written down in
`Parse.dropped`.
"""

from __future__ import annotations

import re
from typing import Any

from georef.parsing import ground
from georef.parsing.schema import (
    DIRECTIONS,
    KINDS,
    QUALIFIERS,
    RISKS,
    Elevation,
    Parse,
    Place,
    Relation,
)


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        out = []
        for v in value:
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, dict):
                text = v.get("text") or v.get("span") or v.get("name")
                if isinstance(text, str):
                    out.append(text)
        return out
    return []


def _dicts(value: Any) -> list[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", ".").strip())
        except ValueError:
            return None
    return None


def _ground_list(values: list[str], label: str, field: str, dropped: list[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        actual = ground.find_span(value, label)
        if actual is None:
            dropped.append(f"{field}: {value!r} is not in the label")
        elif actual not in out:
            out.append(actual)
    return out


def _spans(text: str, label: str) -> list[tuple[int, int]]:
    out, start = [], label.find(text)
    while start != -1:
        out.append((start, start + len(text)))
        start = label.find(text, start + 1)
    return out


def _only_inside(text: str, containers: list[str], label: str) -> bool:
    """True when every occurrence of `text` in the label lies inside one of `containers`."""
    boxes = [box for c in containers for box in _spans(c, label)]
    occurrences = _spans(text, label)
    return bool(occurrences) and all(
        any(b0 <= s0 and s1 <= b1 for b0, b1 in boxes) for s0, s1 in occurrences
    )


_ENCLOSED = re.compile(r"^\s*[(\[\"'“«,]+\s*(.*?)\s*[)\]\"'”»]+\s*$")
_WITH_UNIT = re.compile(r"^(?P<outer>[^()]*\S)\s*\((?P<inner>[^()]+)\)$")


def _raw_places(raw: Any) -> list[tuple[str, str]]:
    """(text, query) pairs from one model item, packaging undone.

    A name wrapped in brackets or quotes ("(PI)") loses them, and "Name (Unit)" written as
    one span is two places, as the prompt asks: both are facts about characters, not about
    any language.
    """
    if isinstance(raw, str):
        text, query = raw, raw
    elif isinstance(raw, dict):
        text = raw.get("text") or raw.get("span") or raw.get("name") or ""
        query = raw.get("query") or text
    else:
        return []
    if not isinstance(text, str) or not text.strip():
        return []
    query = query if isinstance(query, str) else text
    m = _ENCLOSED.match(text)
    if m and m.group(1):
        text = m.group(1)
        q = _ENCLOSED.match(query)
        query = q.group(1) if q and q.group(1) else query
    m = _WITH_UNIT.match(text.strip())
    if m:
        q = _WITH_UNIT.match(query.strip())
        outer_q, inner_q = (q.group("outer"), q.group("inner")) if q else (m.group("outer"),
                                                                            m.group("inner"))
        return [(m.group("outer"), outer_q), (m.group("inner"), inner_q)]
    return [(text, query)]


def _place(text: str, query: str, label: str, dropped: list[str]) -> Place | None:
    actual = ground.find_span(text, label)
    if actual is None:
        dropped.append(f"places: {text!r} is not in the label")
        return None
    plain = actual.replace("*", "").strip()
    query = query.replace("*", "").strip() if isinstance(query, str) else plain
    reading = ground.classify_query(actual, query) if query else "as_written"
    if reading == "rejected":
        dropped.append(f"places: query {query!r} for {actual!r} names another place; "
                       "kept as written")
        query, reading = plain, "as_written"
    if reading == "as_written":
        query = plain if ground.fold(query) == ground.fold(plain) else query
    return Place(text=actual, query=query or plain, reading=reading,
                 doubtful=ground.is_doubtful(actual, label))


def _elevation(raw: dict, label: str, dropped: list[str]) -> Elevation | None:
    text = raw.get("text") or raw.get("span") or raw.get("verbatim_span") or ""
    actual = ground.find_span(text, label) if isinstance(text, str) else None
    if actual is None:
        dropped.append(f"elevations: {text!r} is not in the label")
        return None
    low = _number(raw.get("min", raw.get("minimum")))
    high = _number(raw.get("max", raw.get("maximum")))
    for name, value in (("min", low), ("max", high)):
        if not ground.number_written(value, actual):
            dropped.append(f"elevations: {name} {value} is not written in {actual!r}")
            return None
    if low is None and high is None:
        dropped.append(f"elevations: {actual!r} has no number")
        return None
    if low is not None and high is not None and low > high:
        low, high = high, low
    unit = raw.get("unit") or ""
    if not isinstance(unit, str):
        unit = ""
    if unit and ground.find_span(unit, actual) is None:
        # The model cut the span short of a unit written right beside it ("a m. 380":
        # span "380", unit "m" or "m."): widen the span to the label's own text.
        u, a = re.escape(unit.strip()), re.escape(actual)
        beside = re.search(rf"{u}\.?\s*{a}|{a}\s*{u}\.?", label, re.IGNORECASE)
        if beside:
            actual = beside.group(0)
    if unit and ground.find_span(unit, actual) is None:
        dropped.append(f"elevations: unit {unit!r} is not written in {actual!r}; set to ''")
        unit = ""
    elif unit:
        unit = ground.find_span(unit, actual) or unit
    qualifier = raw.get("qualifier")
    if qualifier not in QUALIFIERS:
        qualifier = "single" if low == high else "range"
    return Elevation(text=actual, min=low, max=high, unit=unit, qualifier=qualifier)


def _relation(raw: dict, label: str, places: list[Place],
              dropped: list[str], habitat: list[str] = ()) -> Relation | None:
    text = raw.get("text") or raw.get("span") or raw.get("verbatim_span") or ""
    actual = ground.find_span(text, label) if isinstance(text, str) else None
    if actual is None:
        dropped.append(f"relations: {text!r} is not in the label")
        return None
    kind = raw.get("kind")
    if kind not in KINDS:
        dropped.append(f"relations: kind {kind!r} of {actual!r} is not one of {KINDS}")
        return None
    texts = [p.text for p in places]
    hab_folded = [ground.fold(h) for h in habitat]
    anchors = []
    for anchor in _strings(raw.get("anchors")):
        grounded = ground.find_span(anchor, label)
        if grounded is None:
            dropped.append(f"relations: anchor {anchor!r} is not in the label")
            continue
        if grounded not in texts:
            gf = ground.fold(grounded)
            if gf and any(gf in hf for hf in hab_folded):
                dropped.append(f"relations: anchor {grounded!r} is inside habitat; skipped")
                continue
            # An anchor is a named place by definition: list it, and say so.
            places.append(Place(text=grounded, query=grounded.replace("*", "").strip(),
                                reading="as_written",
                                doubtful=ground.is_doubtful(grounded, label)))
            texts.append(grounded)
            dropped.append(f"relations: anchor {grounded!r} was not among the places; added")
        if grounded not in anchors:
            anchors.append(grounded)
    if not anchors:
        dropped.append(f"relations: {actual!r} has no anchor in the label")
        return None
    subject = raw.get("subject") or ""
    subject = ground.find_span(subject, label) if isinstance(subject, str) and subject else ""
    subject = subject or ""
    distance = _number(raw.get("distance", raw.get("distanceValue")))
    if not ground.number_written(distance, actual):
        dropped.append(f"relations: distance {distance} is not written in {actual!r}")
        distance = None
    unit = raw.get("unit", raw.get("distanceUnit")) or ""
    unit = (ground.find_span(unit, actual) or "") if isinstance(unit, str) and unit else ""
    direction = raw.get("direction") or ""
    direction = direction.upper().strip() if isinstance(direction, str) else ""
    if direction not in DIRECTIONS:
        dropped.append(f"relations: direction {direction!r} is not a compass point")
        direction = ""
    return Relation(text=actual, kind=kind, subject=subject, anchors=anchors,
                    distance=distance, unit=unit, direction=direction)


def validate(record: dict, label: str) -> Parse:
    """One model record for `label`, checked span by span."""
    dropped: list[str] = []
    heading = _ground_list(_strings(record.get("heading")), label, "heading", dropped)

    places: list[Place] = []
    raw_places = record.get("places")
    for raw in raw_places if isinstance(raw_places, list) else []:
        for text, query in _raw_places(raw):
            place = _place(text, query, label, dropped)
            if place is None or place.text in [p.text for p in places]:
                continue
            if heading and _only_inside(place.text, heading, label):
                dropped.append(f"places: {place.text!r} is inside the heading")
                continue
            places.append(place)

    origins = _ground_list(_strings(record.get("origins")), label, "origins", dropped)
    for origin in origins:
        if origin in [p.text for p in places]:
            dropped.append(f"places: {origin!r} is also an origin; kept as origin only")
            places = [p for p in places if p.text != origin]

    habitat = _ground_list(_strings(record.get("habitat")), label, "habitat", dropped)
    unresolved = _ground_list(_strings(record.get("unresolved")), label, "unresolved", dropped)

    elevations = [e for raw in _dicts(record.get("elevations"))
                  if (e := _elevation(raw, label, dropped)) is not None]
    relations = [r for raw in _dicts(record.get("relations"))
                 if (r := _relation(raw, label, places, dropped, habitat)) is not None]

    risk = record.get("transcription_risk")
    risk = risk.strip().lower() if isinstance(risk, str) else None
    if risk is not None and risk not in RISKS:
        dropped.append(f"transcription_risk: {risk!r} is not one of {RISKS}")
        risk = None
    return Parse(label=label, heading=heading, places=places, origins=origins,
                 habitat=habitat, elevations=elevations, relations=relations,
                 unresolved=unresolved, transcription_risk=risk, dropped=dropped)
