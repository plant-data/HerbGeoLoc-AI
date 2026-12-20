"""A Gemma judge for full candidate localities when the gazetteer cannot settle a close call.

It sees the label, collector, date, collection context, and up to `MAX_LOCALITIES` numbered
complete locality options (coordinates, uncertainty, admin regions, and spatial conflicts).
It returns a candidate number or null; it never writes a place name or coordinate. When none
fits it may name an ISO-2 country code (`look_in`) to re-search once. Every judged answer
routes to human review, and replies are cached on disk.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path

from georef.candidates import index
from georef.candidates.retrieve import Candidate
from georef.parsing import client as _client

MAX_LOCALITIES = 6
LOCALITY_VERSION = "judge-locality-v1"
#: GeoNames feature codes read out for the judge (the rest are shown as the code).
KINDS = {"P": "settlement", "A": "administrative unit", "T": "mountain/landform",
         "H": "water feature", "L": "area/region", "V": "forest/vegetation", "S": "building/spot",
         "R": "road", "U": "undersea"}


@dataclass
class LocalityOption:
    summary: str                                  # e.g. "Monte Morello (IT/FI) — ± 2.4 km"
    places: list[tuple[str, Candidate | None]]
    country: str | None
    lat: float
    lon: float
    radius_km: float
    payload: object = None                        # caller-owned (combo, point)


@dataclass
class LocalityVerdict:
    choice: LocalityOption | None
    confidence: str
    reason: str
    asked: bool
    looked_in: str | None = None


@lru_cache(maxsize=4)
def _prompt(version: str = LOCALITY_VERSION) -> tuple[str, str]:
    folder = resources.files("georef.candidates").joinpath("prompts", version)
    return (folder.joinpath("system.md").read_text().strip(),
            folder.joinpath("user.md").read_text().strip())


@lru_cache(maxsize=1)
def _country_names() -> dict[str, str]:
    rows = index.shared().execute(
        "select cc, arg_min(name, geonameid) from places where fcode in "
        "('PCLI','PCLD','PCLF','PCLS','TERR','PCLIX') group by cc").fetchall()
    return dict(rows)


@lru_cache(maxsize=1)
def _admin1_names() -> dict[tuple[str, str], str]:
    rows = index.shared().execute(
        "select cc, admin1, arg_min(name, geonameid) from places "
        "where fcode = 'ADM1' and admin1 is not null group by cc, admin1").fetchall()
    return {(cc, a1): name for cc, a1, name in rows}


@lru_cache(maxsize=4096)
def infer_admin(
    cc: str | None, lat_r2: float, lon_r2: float,
) -> tuple[str | None, str | None, int | None]:
    """Infer `(admin1, admin2, None)` from the nearest GeoNames place.

    Used when OSM / Overture candidates carry `admin1=None` or `admin2=None` (so the
    judge never sees a bare country name and hallucinates the wrong region). Nearby
    elevation synthesis is intentionally omitted (3rd element is always `None`).
    """
    if not cc:
        return None, None, None
    row = index.shared().execute(
        "select admin1, admin2, "
        "       ((lat - ?) * (lat - ?) + (lon - ?) * (lon - ?)) as d2 "
        "from places "
        "where cc = ? and admin1 is not null "
        "  and lat between ? and ? and lon between ? and ? "
        "order by d2 limit 1",
        [lat_r2, lat_r2, lon_r2, lon_r2, cc,
         lat_r2 - 0.25, lat_r2 + 0.25, lon_r2 - 0.25, lon_r2 + 0.25],
    ).fetchone()
    if not row:
        return None, None, None
    a1, a2, _ = row
    return a1, a2, None


def candidate_admin(c: Candidate) -> tuple[str | None, str | None, int | None]:
    """Return `(admin1, admin2, None)` for `c`, enriching missing admin fields."""
    a1, a2 = c.admin1, c.admin2
    if c.cc and (a1 is None or a2 is None):
        ia1, ia2, _ = infer_admin(c.cc, round(c.lat, 2), round(c.lon, 2))
        if a1 is None:
            a1 = ia1
        if a2 is None:
            a2 = ia2
    return a1, a2, None


def describe_collection(
    collection: str | None, cover_label: str = "", empirical_label: str = "",
    focus: frozenset[str] | None = frozenset({"IT"}),
) -> str:
    """"TR; its labels that name a country mostly name Italy (53%), Austria (39%)"."""
    from georef.candidates.hints import DEFAULT_FOCUS, collection_prior

    if focus is None:
        base = (
            f"{collection} (worldwide scope — specimens may come from any country; "
            "do NOT assume any default country unless the label itself points there)"
            if collection else
            "worldwide scope — specimens may come from any country"
        )
    elif not collection:
        base = "unknown"
    else:
        prior = collection_prior(collection)
        if not prior:
            base = collection
        else:
            names = _country_names()
            best = sorted(prior.items(), key=lambda kv: -kv[1])[:3]
            top = ", ".join(f"{names.get(cc, cc)} ({share:.0%})" for cc, share in best)
            if best and best[0][1] >= 0.80:
                base = f"{collection}; its labels that name a country mostly name {top}"
            else:
                base = (
                    f"{collection} (mixed/international collection; top shares among "
                    f"country-named labels: {top} — do NOT assume the top country unless "
                    "the label itself points there)"
                )
    if focus is not None and focus != DEFAULT_FOCUS:
        names = _country_names()
        f_list = ", ".join(names.get(cc, cc) for cc in sorted(focus))
        base = f"{base} | Dataset focus: {f_list}"
    if cover_label:
        base = f"{base} | Herbarium folder (curator-verified): {cover_label}"
    if empirical_label:
        base = f"{base} | Dataset high-confidence distribution: {empirical_label}"
    return base


def render_localities(options: list[LocalityOption]) -> str:
    from georef.locate.extent import gap_km, is_unit, km_between

    countries = _country_names()
    regions = _admin1_names()
    blocks: list[str] = []
    for i, opt in enumerate(options, 1):
        cc_name = countries.get(opt.country or "", opt.country or "unknown")
        pt = (opt.payload[1] if isinstance(opt.payload, tuple) and len(opt.payload) == 2
              else None)
        site_ids = {id(x) for x in pt.on} if pt is not None else set()
        # Show the site's region/province in the header so distant candidates are immediately
        # distinguishable even for OSM/Overture rows whose own admin1/admin2 are NULL.
        hdr_parts = [cc_name]
        if pt is not None and pt.on:
            sa1, sa2, _ = candidate_admin(pt.on[0])
            sreg = regions.get((pt.on[0].cc or "", sa1 or ""))
            if sreg and sreg != opt.summary:
                hdr_parts.append(sreg)
            if sa2:
                hdr_parts.append(sa2)
        hdr_loc = "/".join(hdr_parts)
        conflicts: list[str] = []
        if pt is not None and not (pt.how in ("between", "from_to", "along") and len(pt.on) >= 2):
            fine = [c for _, c in opt.places if c is not None and not is_unit(c)]
            for s in pt.on:
                if is_unit(s):
                    continue
                for o in fine:
                    if o is not s and gap_km(s, o) > 25.0:
                        d = km_between(s.lat, s.lon, o.lat, o.lon)
                        conflicts.append(f"{s.name} lies {d:.0f} km from {o.name}")
        warn = f" [CONFLICT: {'; '.join(conflicts)}]" if conflicts else ""
        lines = [f"[{i}] {opt.summary} ({hdr_loc}, {opt.lat:.3f}, {opt.lon:.3f}, "
                 f"radius {opt.radius_km:.1f} km){warn}"]
        for text, c in opt.places:
            if c is None:
                lines.append(f"    - '{text}' -> (not found)")
                continue
            kind = KINDS.get(c.fclass or "", "place")
            a1, a2, _ = candidate_admin(c)
            parts = [countries.get(c.cc, c.cc or "?")]
            reg = regions.get((c.cc or "", a1 or ""))
            if reg and reg != c.name:
                parts.append(reg)
            if a2:
                parts.append(a2)
            loc = "/".join(parts)
            via = (f", matched '{c.matched}'"
                   if c.matched and c.matched.lower() != c.name.lower() else "")
            if (c.fcode == "LCTY" and c.source == "osm" and c.extent_km is None
                    and not c.source_id.startswith("osm:relation")):
                tier = ", OSM locality point"
            elif c.source == "wikidata":
                tier = ", Wikidata"
            elif c.fcode in ("PPLC", "PPLA", "PPLA2", "PPLA3", "ADM3"):
                tier = ", municipality"
            else:
                tier = ""
            d = km_between(opt.lat, opt.lon, c.lat, c.lon)
            dist = "" if id(c) in site_ids else f", {d:.1f} km from site"
            tag = " [SITE]" if id(c) in site_ids else ""
            lines.append(
                f"    - '{text}' -> {c.name}{tag} ({kind}, {c.fcode}, {loc}{via}{tier}, "
                f"{c.method}{dist})")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


class Judge:
    def __init__(self, endpoint=None, cache: Path | str | None = None):
        self.endpoint = (endpoint if isinstance(endpoint, _client.Endpoint)
                         else _client.endpoint(endpoint))
        self.cache = _client.ReplyCache(cache)
        self._client = None
        self._client_lock = threading.Lock()

    def get_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = _client.make_client(self.endpoint)
        return self._client

    def ask_locality(self, label: str, options: list[LocalityOption], collector: str = "",
                     date: str = "", research=None,
                     collection: str | None = None,
                     cover_label: str = "",
                     empirical_label: str = "",
                     focus: frozenset[str] | None = frozenset({"IT"})) -> LocalityVerdict:
        """Ask the judge to choose among complete candidate localities for the full label."""
        shown = options[:MAX_LOCALITIES]
        about = describe_collection(collection, cover_label=cover_label,
                                    empirical_label=empirical_label, focus=focus)
        verdict, look_in = self._ask_locality(label, shown, collector, date, about)
        if verdict.choice is None and look_in and research is not None:
            again = research(look_in)[:MAX_LOCALITIES]
            if again:
                verdict, _ = self._ask_locality(label, again, collector, date, about)
                verdict.looked_in = look_in
        return verdict

    def _ask_locality(self, label: str, shown: list[LocalityOption], collector: str,
                      date: str, about: str) -> tuple[LocalityVerdict, str | None]:
        system, user = _prompt(LOCALITY_VERSION)
        message = user.format(label=label, collector=collector or "unknown",
                              date=date or "unknown", collection=about,
                              candidates=render_localities(shown))
        key = hashlib.sha256(
            f"{LOCALITY_VERSION}\x00{self.endpoint.model}\x00{system}\x00{message}".encode()
        ).hexdigest()[:20]
        content = self.cache.get(key)
        if content is None:
            import time

            for attempt in range(3):
                reply = self.get_client().chat.completions.create(
                    model=self.endpoint.model, temperature=0, max_tokens=160,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": message}],
                    extra_body=self.endpoint.extra_body or None)
                if getattr(reply, "choices", None):
                    content = reply.choices[0].message.content or ""
                    break
                time.sleep(2.0 * (attempt + 1))
            else:
                content = ""
            if content:
                self.cache.put(key, content, label=label, kind="locality")
        try:
            data = _client.parse_reply(content)
        except (ValueError, TypeError):
            return LocalityVerdict(None, "low", "unreadable reply", asked=True), None
        choice = data.get("choice")
        valid = isinstance(choice, int) and 1 <= choice <= len(shown)
        picked = shown[choice - 1] if valid else None
        look_in = data.get("look_in")
        look_in = look_in.upper() if isinstance(look_in, str) and len(look_in) == 2 else None
        return LocalityVerdict(picked, str(data.get("confidence", "")),
                               str(data.get("reason", ""))[:200], asked=True), look_in
