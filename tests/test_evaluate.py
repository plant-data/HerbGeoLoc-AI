"""Tests for Block 3 benchmark scoring, uncertainty calibration, and Italy/foreign checks."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from georef.locate.evaluate import (
    GoldRow,
    PredRow,
    evaluate,
    format_report,
    load_gold,
    load_predictions,
)


def _gold(rid: str, cc: str, lat: float | None, lon: float | None,
          locatable: bool | None = True, rad: float | None = None) -> GoldRow:
    return GoldRow(rid, f"OCC:{rid}", "FI-GEN", f"sheet {rid}", cc, lat, lon, rad, locatable)


def _pred(rid: str, status: str, cc: str, foreign: bool, lat: float | None, lon: float | None,
          radius_m: float | None) -> PredRow:
    return PredRow(rid, f"OCC:{rid}", status, cc, foreign, lat, lon, radius_m,
                   label=f"label {rid}", point_on=f"place: {rid}")


def test_evaluate_splits_italy_and_foreign_and_measures_calibration():
    gold = [
        # B001: Italy, accepted, right (~0.8 km error, inside 2000 m radius)
        _gold("B001", "IT", 44.000, 9.000),
        # B002: Italy, accepted, WRONG (~11 km error, outside 1500 m radius -> silent error)
        _gold("B002", "IT", 44.000, 9.000),
        # B003: Italy, review, right (~1 km error, inside 3000 m radius)
        _gold("B003", "IT", 45.000, 11.000),
        # B004: Foreign (CH), accepted, right (~1.1 km error, inside 2000 m radius)
        _gold("B004", "CH", 45.930, 9.020),
        # B005: Foreign (AT), mis-flagged as Italy -> FN for foreign check
        _gold("B005", "AT", 47.200, 12.400),
        # B006: Unlocatable, properly abstained
        _gold("B006", "", None, None, locatable=False),
        # B007: Unannotated yet -> ignored
        _gold("B007", "", None, None, locatable=None),
    ]
    preds = {
        "OCC:B001": _pred("B001", "accepted", "IT", False, 44.005, 9.005, 2000),
        "OCC:B002": _pred("B002", "accepted", "IT", False, 44.100, 9.000, 1500),
        "OCC:B003": _pred("B003", "review", "IT", False, 45.008, 11.000, 3000),
        "OCC:B004": _pred("B004", "accepted", "CH", True, 45.931, 9.020, 2000),
        "OCC:B005": _pred("B005", "review", "IT", False, 46.700, 12.200, 2000),
        "OCC:B006": _pred("B006", "abstained", "", False, None, None, None),
        "OCC:B007": _pred("B007", "accepted", "IT", False, 43.000, 12.000, 1000),
    }

    rep = evaluate(gold, preds)
    assert rep.total_gold == 7
    assert rep.annotated == 6
    assert rep.overall.n_locatable == 5
    assert rep.overall.n_unlocatable == 1
    assert rep.overall.n_false_on_unlocatable == 0
    assert rep.overall.n_missed_locatable == 0

    # 3 of 5 locatable points fall inside their predicted radius (B001, B003, B004)
    assert rep.overall.inside_radius == pytest.approx(3 / 5)
    # Auto-accept coverage: 3 of 5 locatable; 2 of 3 inside radius (B001, B004)
    assert rep.overall.accepted_coverage == pytest.approx(3 / 5)
    assert rep.overall.accepted_inside_radius == pytest.approx(2 / 3)
    assert [it.gold.id for it in rep.overall.accepted_failures] == ["B002"]

    # Italy vs foreign slices
    assert rep.italy.n_locatable == 3
    assert rep.italy.inside_radius == pytest.approx(2 / 3)
    assert rep.foreign.n_locatable == 2
    assert rep.foreign.inside_radius == pytest.approx(1 / 2)

    # Foreign-country check: B004=TP, B005=FN, B001/B002/B003=TN, 0 FP
    assert (rep.foreign_check.tp, rep.foreign_check.fp,
            rep.foreign_check.fn, rep.foreign_check.tn) == (1, 0, 1, 3)
    assert rep.foreign_check.precision == pytest.approx(1.0)
    assert rep.foreign_check.recall == pytest.approx(0.5)

    text = format_report(rep)
    assert "Italy (IT)" in text
    assert "Foreign (GeoNames only)" in text
    assert "OCC:B002" in text


def test_csv_roundtrip_loaders(tmp_path: Path):
    gold_csv = tmp_path / "gold.csv"
    pred_csv = tmp_path / "preds.csv"
    with gold_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "occurrenceID", "collection", "sheet_locality", "true_country",
            "true_lat", "true_lon", "true_radius_m", "locatable", "notes",
        ])
        w.writeheader()
        w.writerow({"id": "B001", "occurrenceID": "FI:1", "collection": "FI-GEN",
                    "sheet_locality": "Pignone", "true_country": "IT", "true_lat": "44.18",
                    "true_lon": "9.72", "true_radius_m": "500", "locatable": "yes", "notes": ""})
    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "id", "occurrenceID", "status", "country", "foreign", "decimalLatitude",
            "decimalLongitude", "coordinateUncertaintyInMeters", "verbatimLocality",
            "point_on", "reasons",
        ])
        w.writeheader()
        w.writerow({"id": "B001", "occurrenceID": "FI:1", "status": "accepted", "country": "IT",
                    "foreign": "False", "decimalLatitude": "44.181", "decimalLongitude": "9.721",
                    "coordinateUncertaintyInMeters": "1500", "verbatimLocality": "Pignone",
                    "point_on": "place: Pignone", "reasons": ""})

    rep = evaluate(load_gold(gold_csv), load_predictions(pred_csv))
    assert rep.annotated == 1
    assert rep.overall.inside_radius == pytest.approx(1.0)
    assert rep.foreign_check.tn == 1
