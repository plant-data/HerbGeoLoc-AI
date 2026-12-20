"""Score Block 3 predictions against an image-verified gold benchmark.

Metrics follow biodiversity-informatics best practices (Wieczorek et al. 2004; Marcer et al.):
  - Point error: median and P90 distance (km), share within 5 / 10 / 25 km
  - Uncertainty calibration: share of true points falling inside the predicted radius
    (`error_m <= coordinateUncertaintyInMeters`), alongside median predicted radius
  - Auto-accept precision: the same metrics restricted to `status == "accepted"`
  - Foreign-country check: precision/recall of `foreign` against `true_country != "IT"`
  - Italy vs. foreign slices reported side by side (Italy is the focus; foreign stays on
    GeoNames only)
"""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from georef.locate.extent import km_between
from georef.locate.route import HOME_COUNTRY


@dataclass(frozen=True)
class GoldRow:
    id: str
    occurrence_id: str
    collection: str
    sheet_locality: str
    true_country: str
    true_lat: float | None
    true_lon: float | None
    true_radius_m: float | None
    locatable: bool | None          # True = locatable, False = unlocatable, None = unannotated
    notes: str = ""

    @property
    def annotated(self) -> bool:
        if self.locatable is False:
            return True
        return self.locatable is True and self.true_lat is not None and self.true_lon is not None

    @property
    def is_foreign(self) -> bool | None:
        return None if not self.true_country else self.true_country.upper() != HOME_COUNTRY


@dataclass(frozen=True)
class PredRow:
    id: str
    occurrence_id: str
    status: str                     # accepted | review | abstained
    country: str
    foreign: bool
    lat: float | None
    lon: float | None
    radius_m: float | None
    label: str = ""
    point_on: str = ""
    reasons: str = ""


@dataclass(frozen=True)
class ItemScore:
    gold: GoldRow
    pred: PredRow
    error_km: float | None
    inside_radius: bool | None      # error_m <= pred.radius_m
    within_combined: bool | None    # error_m <= pred.radius_m + (gold.true_radius_m or 0)


@dataclass
class SliceMetrics:
    name: str
    n_annotated: int = 0
    n_locatable: int = 0
    n_unlocatable: int = 0
    n_predicted: int = 0
    n_accepted: int = 0
    n_review: int = 0
    n_abstained: int = 0
    n_missed_locatable: int = 0
    n_false_on_unlocatable: int = 0
    median_error_km: float | None = None
    p90_error_km: float | None = None
    median_radius_km: float | None = None
    within_5km: float | None = None
    within_10km: float | None = None
    within_25km: float | None = None
    inside_radius: float | None = None
    within_combined: float | None = None
    # Auto-accept subset (locatable records with status == "accepted")
    accepted_coverage: float | None = None
    accepted_median_error_km: float | None = None
    accepted_within_10km: float | None = None
    accepted_inside_radius: float | None = None
    accepted_failures: list[ItemScore] = field(default_factory=list)


@dataclass
class ForeignCheck:
    tp: int = 0    # predicted foreign, actually foreign
    fp: int = 0    # predicted foreign, actually Italy
    fn: int = 0    # predicted Italy, actually foreign
    tn: int = 0    # predicted Italy, actually Italy

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float | None:
        return None if (self.tp + self.fp) == 0 else self.tp / (self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return None if (self.tp + self.fn) == 0 else self.tp / (self.tp + self.fn)


@dataclass
class Report:
    total_gold: int
    annotated: int
    overall: SliceMetrics
    italy: SliceMetrics
    foreign: SliceMetrics
    foreign_check: ForeignCheck


def _float(val: str | None) -> float | None:
    if val is None or not str(val).strip():
        return None
    return float(str(val).strip())


def _bool(val: str | None) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes", "y")


def _locatable(val: str | None) -> bool | None:
    s = str(val or "").strip().lower()
    if s in ("yes", "y", "true", "1"):
        return True
    if s in ("no", "n", "false", "0"):
        return False
    return None


def load_gold(path: Path) -> list[GoldRow]:
    rows: list[GoldRow] = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(GoldRow(
                id=(r.get("id") or r.get("occurrenceID") or "").strip(),
                occurrence_id=(r.get("occurrenceID") or "").strip(),
                collection=(r.get("collection") or "").strip(),
                sheet_locality=(r.get("sheet_locality") or "").strip(),
                true_country=(r.get("true_country") or "").strip().upper(),
                true_lat=_float(r.get("true_lat")),
                true_lon=_float(r.get("true_lon")),
                true_radius_m=_float(r.get("true_radius_m")),
                locatable=_locatable(r.get("locatable")),
                notes=(r.get("notes") or "").strip(),
            ))
    return rows


def load_predictions(path: Path) -> dict[str, PredRow]:
    out: dict[str, PredRow] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            occ = (r.get("occurrenceID") or "").strip()
            rid = (r.get("id") or occ).strip()
            pred = PredRow(
                id=rid,
                occurrence_id=occ,
                status=(r.get("status") or "").strip().lower(),
                country=(r.get("country") or r.get("countryCode") or "").strip().upper(),
                foreign=_bool(r.get("foreign")),
                lat=_float(r.get("decimalLatitude") or r.get("lat")),
                lon=_float(r.get("decimalLongitude") or r.get("lon")),
                radius_m=_float(r.get("coordinateUncertaintyInMeters") or r.get("radius_m")),
                label=(r.get("verbatimLocality") or "").strip(),
                point_on=(r.get("point_on") or "").strip(),
                reasons=(r.get("reasons") or "").strip(),
            )
            if occ:
                out[occ] = pred
            if rid:
                out[rid] = pred
    return out


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _rate(hits: int, total: int) -> float | None:
    return None if total == 0 else hits / total


def _score_slice(name: str, items: list[ItemScore]) -> SliceMetrics:
    m = SliceMetrics(name=name, n_annotated=len(items))
    loc_pred: list[ItemScore] = []
    acc_loc: list[ItemScore] = []
    for it in items:
        if it.pred.status == "accepted":
            m.n_accepted += 1
        elif it.pred.status == "review":
            m.n_review += 1
        elif it.pred.status == "abstained":
            m.n_abstained += 1

        if it.gold.locatable is False:
            m.n_unlocatable += 1
            if it.pred.lat is not None:
                m.n_false_on_unlocatable += 1
            continue

        m.n_locatable += 1
        if it.pred.lat is None or it.error_km is None:
            m.n_missed_locatable += 1
            continue
        loc_pred.append(it)
        if it.pred.status == "accepted":
            acc_loc.append(it)

    m.n_predicted = len(loc_pred)
    if loc_pred:
        errs = [it.error_km for it in loc_pred if it.error_km is not None]
        rads = [it.pred.radius_m / 1000.0 for it in loc_pred if it.pred.radius_m is not None]
        m.median_error_km = statistics.median(errs)
        m.p90_error_km = _percentile(errs, 0.90)
        m.median_radius_km = statistics.median(rads) if rads else None
        m.within_5km = _rate(sum(e <= 5.0 for e in errs), len(errs))
        m.within_10km = _rate(sum(e <= 10.0 for e in errs), len(errs))
        m.within_25km = _rate(sum(e <= 25.0 for e in errs), len(errs))
        cal = [it.inside_radius for it in loc_pred if it.inside_radius is not None]
        m.inside_radius = _rate(sum(cal), len(cal))
        comb = [it.within_combined for it in loc_pred if it.within_combined is not None]
        m.within_combined = _rate(sum(comb), len(comb))

    m.accepted_coverage = _rate(len(acc_loc), m.n_locatable)
    if acc_loc:
        a_errs = [it.error_km for it in acc_loc if it.error_km is not None]
        m.accepted_median_error_km = statistics.median(a_errs)
        m.accepted_within_10km = _rate(sum(e <= 10.0 for e in a_errs), len(a_errs))
        a_cal = [it.inside_radius for it in acc_loc if it.inside_radius is not None]
        m.accepted_inside_radius = _rate(sum(a_cal), len(a_cal))
        m.accepted_failures = [
            it for it in acc_loc
            if it.inside_radius is False and it.error_km is not None and it.error_km > 5.0
        ]
    return m


def evaluate(gold: list[GoldRow], preds: dict[str, PredRow]) -> Report:
    items: list[ItemScore] = []
    fcheck = ForeignCheck()
    for g in gold:
        if not g.annotated:
            continue
        p = preds.get(g.occurrence_id) or preds.get(g.id)
        if p is None:
            continue
        err = None
        inside = None
        combined = None
        if g.locatable and g.true_lat is not None and g.true_lon is not None \
                and p.lat is not None and p.lon is not None:
            err = km_between(g.true_lat, g.true_lon, p.lat, p.lon)
            if p.radius_m is not None:
                inside = err * 1000.0 <= p.radius_m
                combined = err * 1000.0 <= p.radius_m + (g.true_radius_m or 0.0)
        items.append(ItemScore(g, p, err, inside, combined))

        if p.lat is not None and g.is_foreign is not None:
            if p.foreign and g.is_foreign:
                fcheck.tp += 1
            elif p.foreign and not g.is_foreign:
                fcheck.fp += 1
            elif not p.foreign and g.is_foreign:
                fcheck.fn += 1
            else:
                fcheck.tn += 1

    italy_items = [it for it in items if it.gold.is_foreign is False]
    foreign_items = [it for it in items if it.gold.is_foreign is True]
    return Report(
        total_gold=len(gold),
        annotated=len(items),
        overall=_score_slice("all", items),
        italy=_score_slice("Italy (IT)", italy_items),
        foreign=_score_slice("Foreign (GeoNames only)", foreign_items),
        foreign_check=fcheck,
    )


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v * 100:.1f}%"


def _km(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f} km"


def format_report(rep: Report) -> str:
    lines = [
        f"# Benchmark score ({rep.annotated} / {rep.total_gold} sheets annotated)",
        "",
        "| Slice | n | locatable | accepted | review | abstained | med err | P90 err | <=10km "
        "| inside radius | med radius | acc cov | acc inside rad | acc <=10km |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in (rep.overall, rep.italy, rep.foreign):
        lines.append(
            f"| {s.name} | {s.n_annotated} | {s.n_locatable} | {s.n_accepted} | {s.n_review} "
            f"| {s.n_abstained} | {_km(s.median_error_km)} | {_km(s.p90_error_km)} "
            f"| {_pct(s.within_10km)} | {_pct(s.inside_radius)} | {_km(s.median_radius_km)} "
            f"| {_pct(s.accepted_coverage)} | {_pct(s.accepted_inside_radius)} "
            f"| {_pct(s.accepted_within_10km)} |"
        )
    fc = rep.foreign_check
    lines += [
        "",
        f"Foreign-country check (n={fc.total}): "
        f"TP={fc.tp}, FP={fc.fp}, FN={fc.fn}, TN={fc.tn} "
        f"(precision {_pct(fc.precision)}, recall {_pct(fc.recall)})",
        f"Missed locatable (abstained): {rep.overall.n_missed_locatable} · "
        f"False points on unlocatable: {rep.overall.n_false_on_unlocatable}",
    ]
    if rep.overall.accepted_failures:
        lines += ["", "## Auto-accepted errors (> radius and > 5 km)"]
        for it in rep.overall.accepted_failures:
            rad = "-" if it.pred.radius_m is None else f"{it.pred.radius_m / 1000:.1f} km"
            lines.append(
                f"- `{it.gold.occurrence_id}` ({it.gold.true_country or '?'}): "
                f"err {it.error_km:.1f} km vs radius {rad} · "
                f"{it.pred.point_on} · {it.pred.label!r}"
            )
    return "\n".join(lines) + "\n"
