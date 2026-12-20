"""Tests for curator herbarium folder hints (`CoverHint`) and global Overture polygon extents."""

from __future__ import annotations

import pytest

from georef.candidates import extents, index
from georef.candidates.hints import Hints, cover_from_fields
from georef.locate import Georeference, Locator, damaged
from georef.parsing.schema import Parse, Place

needs_index = pytest.mark.skipif(not index.DATABASE.exists(), reason="no GeoNames index")


def test_cover_from_fields_mappings():
    assert cover_from_fields(subdivision="White") is None
    assert cover_from_fields(subdivision="White?") is None
    assert cover_from_fields(subdivision="I.S.") is None

    blue = cover_from_fields(subdivision="Blue", higher_geography="Italian macroarea")
    assert blue is not None and blue.country_codes == ("IT",) and "Blue" in blue.label

    tosc = cover_from_fields(country_code="IT", state_province="Toscana", subdivision="Toscana")
    assert tosc is not None and Hints(cover=tosc).cover_admin1() == {("IT", "16")}

    tic = cover_from_fields(
        country_code="CH", state_province="Ticino Canton", subdivision="Canton Ticino",
    )
    assert tic is not None and Hints(cover=tic).cover_admin1() == {("CH", "TI")}

    ly = cover_from_fields(country_code="LY", subdivision="AFR-LI")
    assert ly is not None and ly.country_codes == ("LY",)

    ist = cover_from_fields(subdivision="Istria", higher_geography="Istria")
    assert ist is not None and set(ist.country_codes) == {"IT", "HR", "SI"}

    eur = cover_from_fields(subdivision="EUR", continent="Europe")
    assert eur is not None and eur.continent == "EUR_NON_IT"
    eur_ccs = Hints(cover=eur).cover_countries_allowed()
    assert "FR" in eur_ccs and "AT" in eur_ccs and "IT" not in eur_ccs


@needs_index
def test_cover_hint_disambiguates_regional_homonym():
    p = Parse(
        label="San Giovanni",
        places=[Place("San Giovanni", "San Giovanni", "as_written", False)],
    )
    loc = Locator(use_judge=False)
    tosc = cover_from_fields(country_code="IT", state_province="Toscana", subdivision="Toscana")
    piem = cover_from_fields(country_code="IT", state_province="Piemonte", subdivision="Piemonte")

    g_tosc = loc.locate(p, collection="FI", cover=tosc)
    g_piem = loc.locate(p, collection="FI", cover=piem)
    assert g_tosc.point is not None
    assert (g_tosc.point.on[0].cc, g_tosc.point.on[0].admin1) == ("IT", "16")
    assert g_piem.point is not None
    assert (g_piem.point.on[0].cc, g_piem.point.on[0].admin1) == ("IT", "12")

    # Right cover ADM1 with mild fuzzy or wrong feature class outranks exact match in wrong ADM1.
    from georef.candidates.retrieve import Candidate
    from georef.locate.choose import choose

    wrong_exact = Candidate(
        1, "Monte X", "Monte X", "exact", 0, 43.7, 10.5, "T", "MT", "IT", "16", "PI", None, False,
        context=2, fit=0,
    )
    right_fuzzy = Candidate(
        2, "Monte Y", "Monte Y", "fuzzy", 1, 45.7, 7.3, "T", "MT", "IT", "19", "AO", None, False,
        context=1, fit=1, ocr_cost=0.7,
    )
    right_wrong_fit = Candidate(
        3, "San Z", "San Z", "exact", 0, 45.7, 7.3, "P", "PPL", "IT", "19", "AO", None, False,
        context=1, fit=2,
    )
    right_heavy_fuzzy = Candidate(
        4, "Monte ZZ", "Monte ZZ", "fuzzy", 2, 45.7, 7.3, "T", "MT", "IT", "19", "AO", None, False,
        context=1, fit=1, ocr_cost=2.0,
    )
    cov_vda = {("IT", "19")}
    assert choose([[right_fuzzy, wrong_exact]], cover_admin1=cov_vda).best.chosen[0] is right_fuzzy
    assert (
        choose([[right_wrong_fit, wrong_exact]], cover_admin1=cov_vda).best.chosen[0]
        is right_wrong_fit
    )
    assert (
        choose([[right_heavy_fuzzy, wrong_exact]], cover_admin1=cov_vda).best.chosen[0]
        is wrong_exact
    )

    # Site outside cover_admin1 is capped at `medium` confidence (never `high`).
    p_out = Parse(
        label="Gonars (Udine).",
        places=[
            Place("Gonars", "Gonars", "as_written", False),
            Place("Udine", "Udine", "as_written", False),
        ],
    )
    ven = cover_from_fields(country_code="IT", state_province="Veneto", subdivision="Veneto")
    g_out = loc.locate(p_out, collection="FI", cover=ven)
    assert g_out.status == "accepted" and g_out.point is not None
    assert g_out.point.on[0].admin1 == "06"
    assert g_out.confidence == "medium"
    assert "outside curator cover region" in (g_out.confidence_reason or "")


@needs_index
def test_cover_hint_supersedes_collector_prose_language():
    p = Parse(
        label="Lungo la costa sabbiosa presso Tripoli",
        places=[Place("Tripoli", "Tripoli", "as_written", False)],
    )
    ly = cover_from_fields(country_code="LY", subdivision="AFR-LI")
    geo = Locator(use_judge=False).locate(p, collection="FI", cover=ly)
    assert geo.point is not None and geo.country == "LY"


@needs_index
def test_global_polygon_extents_enrich_foreign_localities():
    if extents.shared() is None:
        pytest.skip("no global extents index")
    p = Parse(label="Environs de Paris", places=[Place("Paris", "Paris", "as_written", False)])
    eur = cover_from_fields(subdivision="EUR", continent="Europe")
    geo = Locator(use_judge=False).locate(p, collection="FI", cover=eur)
    assert geo.point is not None and geo.country == "FR"
    site = geo.point.on[0]
    assert site.extent_km is not None and site.extent_km > 3.0 and site.bbox is not None
    assert "Overture polygon extent" in (geo.to_dwc()["georeferenceSources"] or "")


@needs_index
def test_damaged_infer_scope_uses_cover_hint():
    p = Parse(
        label="M.te Xyz* in bosco",
        places=[Place("M.te Xyz*", "Monte Xyz", "as_written", True)],
    )
    geo = Georeference(p.label, "abstained")
    tosc = cover_from_fields(country_code="IT", state_province="Toscana", subdivision="Toscana")
    assert damaged._infer_scope(p, geo, Hints(label=p.label, cover=tosc), "FI") == ("IT", "16")
    ly = cover_from_fields(country_code="LY", subdivision="AFR-LI")
    assert damaged._infer_scope(p, geo, Hints(label=p.label, cover=ly), "FI") == ("LY", None)
