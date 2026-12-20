"""Block 3 tests: geometry, joint scoring, extents, routing, confidence, and spatial guards."""

from __future__ import annotations

import pytest

from georef.candidates import index, italy
from georef.candidates.judge import LocalityOption, LocalityVerdict
from georef.candidates.retrieve import Candidate
from georef.locate import (
    Locator,
    _is_unanchored_vague,
    _promote_bare_headings,
    _same_named_option,
    damaged,
    extent,
    geometry,
    route,
)
from georef.locate.choose import AGREE, Combination, choose, pair, unary
from georef.locate.extent import km_between
from georef.parsing.schema import Elevation, Parse, Place, Relation

needs_index = pytest.mark.skipif(not index.DATABASE.exists(), reason="no GeoNames index")
needs_italy = pytest.mark.skipif(
    not (index.DATABASE.exists() and italy.available()),
    reason="no Italy OSM/Wikidata index",
)


def _cand(name: str, lat: float, lon: float, fcode: str = "PPL", fclass: str = "P", **kw):
    return Candidate(
        kw.pop("gid", 1), name, name, kw.pop("method", "exact"), 0, lat, lon,
        fclass, fcode, kw.pop("cc", "IT"), kw.pop("admin1", "08"),
        kw.pop("admin2", "SP"), None, False, **kw,
    )


def _parse(label: str, places, relations=(), elevations=()) -> Parse:
    return Parse(
        label,
        places=[Place(t, q, "as_written", False) for t, q in places],
        relations=list(relations),
        elevations=list(elevations),
    )


PIGNONE = _parse(
    "Calcari lungo la strada fra Pignone e Casale, presso il M. Serramarzo, a. q. 250 m. "
    "circa Valle di Vara-liguria orientale.",
    [("Pignone", "Pignone"), ("Casale", "Casale"), ("M. Serramarzo", "Monte Serramarzo"),
     ("Valle di Vara", "Valle di Vara"), ("liguria orientale", "liguria orientale")],
    [Relation("lungo la strada fra Pignone e Casale", "between", "", ["Pignone", "Casale"],
              None, "", ""),
     Relation("presso il M. Serramarzo", "near", "", ["M. Serramarzo"], None, "", "")],
    [Elevation("a. q. 250 m. circa", 250, 250, "m", "approximate")],
)


# --- Geometry & elevations ---------------------------------------------------------------


def test_offset_between_and_one_end_geometry():
    lat, lon = geometry.destination(44.0, 9.0, 10.0, 0)
    assert lon == pytest.approx(9.0) and km_between(44.0, 9.0, lat, lon) == pytest.approx(10.0)
    lat_e, lon_e = geometry.destination(44.0, 9.0, 10.0, 90)
    assert lat_e == pytest.approx(44.0, abs=0.01) and lon_e > 9.0

    a, b = _cand("A", 44.0, 9.0), _cand("B", 44.0, 9.2)
    rel_bet = Relation("fra A e B", "between", "", ["A", "B"], None, "", "")
    pt_bet = geometry.locate({"A": a, "B": b}, [rel_bet], [])
    half = km_between(44.0, 9.0, 44.0, 9.2) / 2
    assert km_between(pt_bet.lat, pt_bet.lon, 44.0, 9.1) < 0.1
    assert pt_bet.radius_km == pytest.approx(half + 1.0 + geometry.PRECISION_KM)

    rel_off = Relation("3 km N di A", "offset", "", ["A"], 3.0, "km", "N")
    pt_off = geometry.locate({"A": a}, [rel_off], [])
    assert km_between(a.lat, a.lon, pt_off.lat, pt_off.lon) == pytest.approx(3.0, rel=1e-3)
    assert pt_off.parts["distance precision"] == pytest.approx(0.5)
    assert pt_off.parts["direction ±22.5°"] == pytest.approx(3.0 * 0.3827, rel=1e-3)

    pt_one = geometry.locate({"A": a, "B": None}, [rel_bet], ["B"])
    assert (pt_one.lat, pt_one.lon) == (44.0, 9.0)
    assert pt_one.parts["one end not found"] == geometry.ONE_END_KM
    assert pt_one.parts["unmatched name"] == pytest.approx(1.0)  # hypot(4, 3) - 4

    # Small point anchor adds MICROTOPONYM_KM linearly; enclosing unit adds no external halo.
    pt_small = geometry.locate({"A": a}, [], ["Subsite"])
    assert pt_small.parts["unmatched name"] == geometry.MICROTOPONYM_KM
    reg = _cand("Reg", 44.0, 9.0, fclass="A", fcode="ADM1", bbox=(43.5, 8.5, 44.5, 9.5))
    pt_reg = geometry.locate({"Reg": reg}, [], ["Subsite"])
    assert "unmatched name" not in pt_reg.parts
    assert pt_reg.radius_km == pytest.approx(extent.polygon_radius_km(reg) + geometry.PRECISION_KM)

    # Off-center settlement polygon uses bbox semi-major span (not farthest corner);
    # `between` caps municipality endpoint polygons to urban extent rather than rural exclaves.
    poly_a = _cand("PA", 44.0, 9.0, fcode="PPLA3", bbox=(43.5, 8.9, 44.02, 9.2))
    assert extent.polygon_radius_km(poly_a) < km_between(43.5, 8.9, 44.02, 9.2) / 2
    rel_poly = Relation("fra PA e B", "between", "", ["PA", "B"], None, "", "")
    pt_bet_poly = geometry.locate({"PA": poly_a, "B": b}, [rel_poly], [])
    assert pt_bet_poly.radius_km == pytest.approx(half + 1.5 + geometry.PRECISION_KM)


def test_elevation_conversion_quota_metric_and_implausible_span_filter():
    for elev, expected in (
        (Elevation("1500 m", 1500, 1500, "m", "single"), (1500, 1500)),
        (Elevation("3000 ft", 3000, 3000, "ft", "single"), (914, 914)),
        (Elevation("1500", 1500, 1500, "", "single"), (None, None)),
        (Elevation("7-800 m", 700, 800, "m", "range"), (700, 800)),
    ):
        assert geometry.elevation_m([elev]) == expected

    assert geometry.elevation_info(
        [Elevation("q. 920", 920, 920, "", "approximate")], assume_metric=False,
    ) == (920, 920, True)
    assert geometry.elevation_info(
        [Elevation("Alt. 800", 800, 800, "", "single")], assume_metric=True,
    ) == (800, 800, True)
    assert geometry.scoring_elevation(550, 600) == 575.0
    assert geometry.scoring_elevation(600, 5500) is None
    assert geometry.scoring_elevation(None, None) is None


def test_strada_di_directional_destination_and_coarse_area_ranking():
    oschiri = _cand("Oschiri", 40.720, 9.101, fcode="PPLA3", gid=1)
    chilivani = _cand("Chilivani", 40.611, 8.936, fcode="PPL", gid=2)
    pt = geometry.locate(
        {"Oschiri": oschiri, "Chilivani": chilivani}, [], [],
        label="Sardegna - Oschiri, Lungo un rio, sulla strada di Chilivani.",
    )
    assert pt is not None and pt.on == [oschiri]

    area = _cand("Ogliastra", 39.933, 9.617, fclass="L", fcode="AREA", admin1="14", gid=1)
    town = _cand("Villagrande Strisaili", 39.959, 9.509, fcode="PPLA3", admin1="14",
                 admin2="NU", bbox=(39.88, 9.40, 40.08, 9.62), extent_km=28.0, gid=2)
    assert geometry._is_coarse_container(area) is True
    assert geometry.finest([area, town]) is town


def test_rule_b_keeps_unique_in_town_mountain():
    cuglieri = _cand("Cuglieri", 40.188, 8.568, fcode="PPLA3", admin1="14", admin2="OR",
                     bbox=(40.10, 8.45, 40.25, 8.65), extent_km=25.0, gid=1)
    m_ferru_1 = _cand("Monte Ferru", 40.133, 8.600, fclass="T", fcode="MT",
                      admin1="14", admin2="OR", gid=2)
    m_ferru_2 = _cand("Monte Ferru", 39.720, 9.650, fclass="T", fcode="MT",
                      admin1="14", admin2="NU", gid=3)
    pt = geometry.locate(
        {"Cuglieri": cuglieri, "Monte Ferru": m_ferru_1}, [], [],
        cands={"Cuglieri": [cuglieri], "Monte Ferru": [m_ferru_1, m_ferru_2]},
    )
    assert pt is not None and pt.on == [m_ferru_1]


# --- Joint choice & extent scoring -------------------------------------------------------


def test_choose_coarse_region_does_not_dilute_fine_spatial_conflict():
    sard = _cand("Sardegna", 40.0, 9.0, fclass="A", fcode="ADM1", admin1="14", gid=1)
    aggius = _cand("Aggius", 40.929, 9.065, fcode="PPLA3", admin1="14", admin2="SS",
                   context=1, gid=2)
    pranu = _cand("Pranu", 39.891, 9.241, fclass="L", fcode="LCTY", admin1="14", admin2="NU",
                  context=1, gid=3)
    ch = choose([[sard], [aggius], [pranu]])
    assert ch.best is not None and ch.best.chosen == [sard, aggius, None]
    ch_span = choose([[sard], [aggius], [pranu]], span_pairs={(1, 2)})
    assert ch_span.best is not None and ch_span.best.chosen[2] is pranu


def test_choose_contains_and_pair_agree_for_province_country_order_and_admin00():
    cn = _cand("China", 35.0, 105.0, fclass="A", fcode="PCLI", cc="CN", admin1="00", gid=1)
    sx = _cand("Shaanxi", 36.0, 109.0, fclass="A", fcode="ADM1", cc="CN", admin1="26", gid=2)
    mts = _cand("Range", 34.0, 108.0, fclass="T", fcode="MTS", cc="CN", admin1="00", gid=3)
    assert extent.contains(cn, sx) is True
    assert extent.contains(sx, cn) is None
    assert extent.contains(sx, mts) is None
    assert pair(sx, cn) == AGREE and pair(cn, sx) == AGREE


def test_choose_exact_alias_adm1_beats_wrong_province_village_and_beach_penalty():
    cn = _cand("China", 35.0, 105.0, fclass="A", fcode="PCLI", cc="CN", admin1=None, gid=1)
    sx = _cand("Shaanxi", 35.5, 109.0, fclass="A", fcode="ADM1", cc="CN", admin1="26",
               alias=True, context=2, gid=2)
    vil = _cand("OtherVil", 21.5, 109.0, fcode="PPL", cc="CN", admin1="16", context=2, gid=3)
    ch = choose([[vil], [sx], [cn]])
    assert ch.best is not None and ch.best.chosen[1] is sx and ch.best.chosen[0] is None

    bch = _cand("Spiaggia di Cala Gonone", 40.276, 9.632, fclass="T", fcode="BCH",
                method="core", fit=0)
    ppl = _cand("Cala Gonone", 40.281, 9.630, fcode="PPL", method="exact", fit=1)
    assert unary(ppl, 0, None) > unary(bch, 0, None)


def test_same_named_option_collapses_town_and_province():
    or_town = _cand("Oristano", 39.904, 8.593, fcode="PPLA2", admin1="14", admin2="OR")
    or_prov = _cand("Provincia di Oristano", 40.05, 8.70, fclass="A", fcode="ADM2",
                    admin1="14", admin2="OR")
    assert _same_named_option(geometry._point_on(or_town), geometry._point_on(or_prov)) is True
    v_fi = _cand("Vaglia", 43.907, 11.282, admin1="16", admin2="FI")
    v_ar = _cand("Vaglia", 43.674, 11.972, admin1="16", admin2="AR")
    assert _same_named_option(geometry._point_on(v_fi), geometry._point_on(v_ar)) is False


# --- End-to-end standard Locator & DwC routing -------------------------------------------


@needs_index
def test_unmatched_toponym_between_relation_and_dwc_contract():
    geo = Locator(use_judge=False).locate(PIGNONE)
    chosen = dict(geo.places)
    assert chosen["M. Serramarzo"] is None
    assert (chosen["Casale"].admin2, chosen["Pignone"].admin2) == ("SP", "SP")
    assert geo.point.how == "between" and geo.status == "accepted"
    assert km_between(geo.lat, geo.lon, 44.1839, 9.7188) < 0.3
    assert 4000 <= geo.radius_m <= 11000 and geo.elevation == (250, 250)

    dwc = geo.to_dwc()
    assert dwc["countryCode"] == "IT" and dwc["reviewReasons"] is None
    assert dwc["locality"] == "between Pignone and Casale"
    assert dwc["unmatchedToponyms"] == "M. Serramarzo"
    assert dwc["geodeticDatum"] == "WGS84"
    assert dwc["georeferenceSources"].startswith("GeoNames dump of")
    assert "Point between Pignone" in dwc["georeferenceRemarks"]
    assert "Liguria" in dwc["localityFull"]
    assert dwc["georeferencePathway"] == (
        "retrieve -> choose -> geometry:relation:between -> route:accepted"
    )

    g_off = Locator(use_judge=False).locate(_parse(
        "5 km N di Pignone (SP)", [("Pignone", "Pignone"), ("SP", "SP")],
        [Relation("5 km N di Pignone", "offset", "", ["Pignone"], 5.0, "km", "N")],
    ))
    anc = dict(g_off.places)["Pignone"]
    assert km_between(anc.lat, anc.lon, g_off.lat, g_off.lon) == pytest.approx(5.0, rel=0.01)
    assert g_off.to_dwc()["locality"] == "5 km N of Pignone"


@needs_index
def test_municipality_town_twin_and_spelling_review():
    geo = Locator(use_judge=False).locate(
        _parse("Villa Gantina (Carnia)", [("Villa Gantina", "Villa Gantina"), ("Carnia", "Carnia")])
    )
    site = geo.point.on[0]
    assert (site.name, site.fclass) == ("Villa Santina", "P")
    assert geo.status == "review" and any("spelling match" in r for r in geo.reasons)
    dwc = geo.to_dwc()
    assert dwc["localityFull"] == "Villa Santina, Carnia" and dwc["confidence"] == "high"


@needs_index
def test_foreign_flagging_country_level_and_unit_fallback_routing():
    g_ch = Locator(use_judge=False).locate(_parse(
        "M.te Generoso (a. 1738 m), Alpi Lepontine.",
        [("M.te Generoso", "Monte Generoso"), ("Alpi Lepontine", "Alpi Lepontine")],
    ))
    assert g_ch.status == "accepted" and g_ch.country == "CH" and g_ch.foreign is True

    g_er = Locator(use_judge=False).locate(_parse("Eritrea.", [("Eritrea", "Eritrea")]))
    assert g_er.status == "review" and g_er.country == "ER" and g_er.radius_m > 100_000
    assert any("country-level only" in r for r in g_er.reasons)

    g_unit = Locator(use_judge=False).locate(_parse(
        "Monte Inesistente, Toscana",
        [("Monte Inesistente", "Monte Inesistente"), ("Toscana", "Toscana")],
    ))
    assert g_unit.status == "review" and any("fell back to" in r for r in g_unit.reasons)

    g_var = Locator(use_judge=False).locate(
        _parse("Varena, in silva abiegna.", [("Varena", "Varena")])
    )
    assert g_var.status == "review" and g_var.margin is not None and g_var.margin < 0.05


@needs_index
def test_lone_foreign_adm1_homonym_routes_to_review():
    # A bare foreign ADM1/ADM2 homonym with namesakes across multiple countries and no country
    # context (e.g. 'Westmoreland.' -> JM vs US/CA/GB) must route to review, never auto-accept.
    geo = Locator(use_judge=False).locate(
        _parse("Westmoreland.", [("Westmoreland", "Westmoreland")])
    )
    assert geo.status == "review"
    assert any("names places in" in r for r in geo.reasons)


@needs_italy
def test_abstain_on_unknown_and_heavily_truncated_bang_stubs():
    g_unk = Locator(use_judge=False).locate(_parse("Xqzvbnw.", [("Xqzvbnw", "Xqzvbnw")]))
    assert g_unk.status == "abstained" and g_unk.lat is None and g_unk.confidence == "none"
    assert g_unk.to_dwc()["georeferenceVerificationStatus"] == "unable to georeference"

    for lbl, places in (
        ("Val!, Bos!.", [Place("Val!", "Val", "as_written", True),
                         Place("Bos!", "Bos", "as_written", True)]),
        ("Mon! Pra!.", [Place("Mon! Pra!", "Mont Pra", "as_written", True)]),
    ):
        p = Parse(lbl, places=places, transcription_risk="high")
        geo = Locator(use_judge=False).locate(p)
        assert geo.status == "abstained" and geo.confidence == "none"
        assert damaged.should_recover(p, geo) is False


@needs_italy
def test_italy_polygon_extent_osm_and_wikidata_enrichment():
    g_lake = Locator(use_judge=False).locate(
        _parse("Lago di Garda.", [("Lago di Garda", "Lago di Garda")])
    )
    assert g_lake.country == "IT" and g_lake.radius_m > 25_000
    assert "polygon extent" in g_lake.point.parts

    g_osm = Locator(use_judge=False).locate(_parse(
        "Polada (L. di Garda merid.).",
        [("Polada", "Polada"), ("L. di Garda", "Lago di Garda")],
    ))
    assert g_osm.point.on[0].name == "Polada" and g_osm.point.on[0].source == "osm"
    assert g_osm.status == "accepted" and g_osm.radius_m <= 2000

    g_val = Locator(use_judge=False).locate(
        _parse("Val Raccolana (Udine).", [("Val Raccolana", "Val Raccolana"), ("Udine", "Udine")])
    )
    assert g_val.point.on[0].source == "osm" and 4000 <= g_val.radius_m <= 10_000

    g_wd = Locator(use_judge=False).locate(_parse(
        "Gran Sasso al Pizzo Cefalone.",
        [("Gran Sasso", "Gran Sasso"), ("Pizzo Cefalone", "Pizzo Cefalone")],
    ))
    assert g_wd.point.on[0].name == "Pizzo Cefalone" and g_wd.status == "accepted"


def test_deterministic_abbrev_and_benign_trim_vs_dropped_proper():
    c1 = _cand("Capo Sant'Elia", 39.189, 9.155, fclass="T", fcode="CAPE")
    assert route.spelling(c1, "corrected", "Capo S. Elia", "Capo Sant'Elia") is False
    c2 = _cand("Monte Margiani", 39.47, 8.71, fclass="T", fcode="MT", method="fuzzy")
    assert route.spelling(c2, "verbatim", "Monte Marganai", "Monte Marganai") is True

    assert route._trim_dropped_proper(
        "Regione Scoroddine", _cand("Scoroddine", 40.11, 9.61, method="trim")
    ) is False
    assert route._trim_dropped_proper(
        "Sedda Eremu", _cand("Sedda", 40.25, 9.48, method="trim")
    ) is True


@needs_italy
def test_adjacent_compound_merger_and_prov_monti_elision():
    g1 = Locator(use_judge=False).locate(_parse(
        "Sardegna - S. Vero Milis, Stagni costieri di Su Pallosu.",
        [("Sardegna", "Sardegna"), ("S. Vero", "San Vero"),
         ("Milis", "Milis"), ("Su Pallosu", "Su Pallosu")],
    ))
    assert g1.status == "accepted" and g1.point.on[0].name == "Su Pallosu"

    g2 = Locator(use_judge=False).locate(_parse(
        "Sardegna - Prov. Nuoro, Tacco di Osini.",
        [("Sardegna", "Sardegna"), ("Prov. Nuoro", "Prov. Nuoro"),
         ("Tacco di Osini", "Tacco di Osini")],
    ))
    assert g2.point.on[0].name == "Osini" and g2.status == "review"

    g3 = Locator(use_judge=False).locate(_parse(
        "Sardegna - Monti d'Oliena, Sos Prados.",
        [("Sardegna", "Sardegna"), ("Monti d'Oliena", "Monti d'Oliena"),
         ("Sos Prados", "Sos Prados")],
    ))
    assert g3.point.on[0].name == "Oliena" and g3.status == "review"


@needs_italy
def test_province_code_contradiction_and_exact_region_retention():
    g_cab = Locator(use_judge=False).locate(
        _parse("Cabras (SA).", [("Cabras", "Cabras"), ("SA", "SA")])
    )
    assert g_cab.country == "IT" and g_cab.point.on[0].name == "Cabras"
    assert km_between(g_cab.lat, g_cab.lon, 39.93, 8.53) < 5.0

    g_sar = Locator(use_judge=False).locate(_parse(
        "Sardegna - Formi, Paroli.",
        [("Sardegna", "Sardegna"), ("Formi", "Formi"), ("Paroli", "Paroli")],
    ))
    assert g_sar.country == "IT" and 38.8 <= g_sar.lat <= 41.4

    g_off = Locator(use_judge=False).locate(Parse(
        "Sardegna, Isola S. Antioco paludi a sud-est del paese.",
        places=[Place("Sardegna", "Sardegna", "as_written", False),
                Place("Isola S. Antioco", "Isola Sant'Antioco", "expanded", False),
                Place("paese", "paese", "as_written", False)],
        relations=[Relation("a sud-est del paese", "offset", "", ["paese"], None, "", "SE")],
    ))
    assert g_off.point is not None and g_off.point.on[0].fcode != "PCLI"
    assert km_between(g_off.lat, g_off.lon, 39.05, 8.42) < 15.0


@needs_index
def test_series_heading_disambiguates_homonyms_and_handles_fallback():
    hdr = ["Flora dei Monti Sibillini e Regioni Limitrofe"]
    g_cast = Locator(use_judge=False).locate(Parse(
        f"{hdr[0]}, Castelluccio.",
        places=[Place("Castelluccio", "Castelluccio", "as_written", False)],
        heading=hdr,
    ))
    assert g_cast.status == "accepted" and km_between(g_cast.lat, g_cast.lon, 42.829, 13.206) < 2.0

    g_unm = Locator(use_judge=False).locate(Parse(
        f"{hdr[0]}, Prato Inesistente.",
        places=[Place("Prato Inesistente", "Prato Inesistente", "as_written", False)],
        heading=hdr,
    ))
    assert g_unm.status == "review" and g_unm.point.on[0].name == "Monti Sibillini"

    g_cir = Locator(use_judge=False).locate(Parse(
        f"{hdr[0]}, Circeo di Terracina.",
        places=[Place("Circeo", "Circeo", "as_written", False),
                Place("Terracina", "Terracina", "as_written", False)],
        heading=hdr,
    ))
    assert g_cir.status == "review" and km_between(g_cir.lat, g_cir.lon, 41.24, 13.05) < 15.0
    assert "series heading" in (g_cir.to_dwc()["reviewReasons"] or "")

    g_empty = Locator(use_judge=False).locate(
        Parse(f"{hdr[0]}, Ultimi arbusti.", places=[], heading=hdr)
    )
    assert g_empty.status == "review" and g_empty.point.on[0].name == "Monti Sibillini"


@needs_index
def test_dropped_exact_unambiguous_place_blocks_auto_accept():
    p = _parse(
        "Monte Maolo (Elba), Ericeti granitici, Alt. m 600-700, Camerino (MC) - Italy.",
        [("Monte Maolo", "Monte Maolo"), ("Elba", "Elba"),
         ("Camerino", "Camerino"), ("MC", "MC"), ("Italy", "Italy")],
    )
    geo = Locator(use_judge=False).locate(p)
    assert geo.status == "review" and geo.review_priority == "high" and geo.confidence == "low"
    assert any("dropped exact place" in r for r in geo.reasons)


@needs_italy
def test_confidence_levels_and_transcription_damage_tiers():
    g_high = Locator(use_judge=False).locate(_parse(
        "Norcia, Forche Canapine.",
        [("Norcia", "Norcia"), ("Forche Canapine", "Forche Canapine")],
    ))
    assert g_high.confidence == "high"
    assert Locator(use_judge=False).locate(PIGNONE).confidence == "medium"

    # `!` strictly inside habitat does not downgrade a clean georeference.
    g_hab = Locator(use_judge=False).locate(Parse(
        "Flora dei Monti Sibillini e Regioni Limitrofe, Sassotetto, Faggeta degrad!tae.",
        places=[Place("Sassotetto", "Sassotetto", "as_written", False)],
        habitat=["Faggeta", "degrad!tae"],
        heading=["Flora dei Monti Sibillini e Regioni Limitrofe"],
        transcription_risk="high",
    ))
    assert g_hab.status == "accepted" and g_hab.confidence == "high"

    # Corroborated >= 80% garble -> medium; uncorroborated extend/short garble -> very_low.
    g_visso = Locator(use_judge=False).locate(Parse(
        "Flora dei Monti Sibillini e Regioni Limitrofe, V!sso - Ussita.",
        places=[Place("V!sso", "Visso", "corrected", True),
                Place("Ussita", "Ussita", "as_written", False)],
        heading=["Flora dei Monti Sibillini e Regioni Limitrofe"],
        transcription_risk="high",
    ))
    assert g_visso.status == "review" and g_visso.confidence == "medium"

    g_low_garb = Locator(use_judge=False).locate(Parse(
        "Toscana, Pstoa*.",
        places=[Place("Toscana", "Toscana", "as_written", False),
                Place("Pstoa*", "Pistoia", "corrected", True)],
        transcription_risk="high",
    ))
    assert g_low_garb.status == "review" and g_low_garb.confidence == "very_low"

    # Country-level fallback -> very_low; regionally anchored foreign exact match with an
    # unmatched microsite -> low (separated from very_low).
    g_country = Locator(use_judge=False).locate(_parse(
        "Frankreich, Zyxwvutbach.",
        [("Frankreich", "Frankreich"), ("Zyxwvutbach", "Zyxwvutbach")],
    ))
    assert g_country.status == "review" and g_country.confidence == "very_low"

    g_for_low = Locator(use_judge=False).locate(_parse(
        "Tirol, Innsbruck, Zyxwvutbach.",
        [("Tirol", "Tirol"), ("Innsbruck", "Innsbruck"), ("Zyxwvutbach", "Zyxwvutbach")],
    ))
    assert g_for_low.status == "review" and g_for_low.confidence == "low"


@needs_italy
def test_corroborator_fuzzy_rewrite_and_unmatched_lone_microsite_downgrade():
    g_lone = Locator(use_judge=False).locate(
        _parse("Valdica, Monte Zyxwv.", [("Valdica", "Valdica"), ("Monte Zyxwv", "Monte Zyxwv")])
    )
    assert g_lone.status == "review" and g_lone.confidence == "very_low"

    g_dorg = Locator(use_judge=False).locate(_parse(
        "Sardegna - Dorgali, In Regione Planus.",
        [("Sardegna", "Sardegna"), ("Dorgali", "Dorgali"), ("Planus", "Planus")],
    ))
    assert g_dorg.point.on[0].name == "Dorgali"


@needs_italy
def test_spatial_split_keeps_corroborated_cluster_over_lone_stray():
    p = _parse(
        "Pignone. Pianoro e rocce presso Casale e Val di Vara.",
        [("Pignone", "Pignone"), ("Pianoro", "Pianoro"),
         ("Casale", "Casale"), ("Val di Vara", "Val di Vara")],
    )
    geo = Locator(use_judge=False).locate(p)
    assert geo.point is not None and km_between(geo.lat, geo.lon, 44.18, 9.72) < 15.0
    assert geo.point.on[0].name != "Pianoro"


@needs_italy
def test_drop_lone_spelling_keeps_mutual_cluster_and_locks_region():
    p_cl = Parse(
        "Sardegna, Gruppo del Gennargentu: M.te Brutto presso Arcu Coreboi.",
        places=[
            Place("Sardegna", "Sardegna", "as_written", False),
            Place("Gruppo del Gennargentu", "Gruppo del Gennargentu", "as_written", False),
            Place("M.te Brutto", "M.te Brutto", "as_written", False),
            Place("Arcu Coreboi", "Arcu Coreboi", "as_written", False),
        ],
        relations=[Relation("M.te Brutto presso Arcu Coreboi", "near", "M.te Brutto",
                            ["Arcu Coreboi"], None, "", "")],
    )
    g_cl = Locator(use_judge=False).locate(p_cl)
    assert g_cl.status == "review" and g_cl.point.on[0].admin1 == "14"
    assert "drop_lone_spelling:kept_mutual" in (g_cl.to_dwc()["georeferencePathway"] or "")

    g_lone = Locator(use_judge=False).locate(
        _parse("Sardegna, M.te Brutto.", [("Sardegna", "Sardegna"), ("M.te Brutto", "M.te Brutto")])
    )
    assert g_lone.status == "review" and g_lone.point.on[0].name == "Sardegna"


@needs_index
def test_unconfirmed_foreign_guard_and_bare_heading_promotion():
    g_bad = Locator(use_judge=False).locate(Parse(
        "Siximdunna*.",
        places=[Place("Siximdunna*", "Siximdunna", "as_written", True)],
        transcription_risk="high",
    ))
    assert g_bad.status == "abstained" and g_bad.lat is None
    assert (g_bad.to_dwc()["georeferencePathway"] or "").endswith("abstain_unconfirmed_foreign")

    g_ok = Locator(use_judge=False).locate(Parse(
        "Herbarium Italica, Corsica, Calvi.",
        places=[Place("Corsica", "Corsica", "as_written", False),
                Place("Calvi", "Calvi", "as_written", False)],
        heading=["Herbarium Italica"],
    ))
    assert g_ok.status == "accepted" and g_ok.country == "FR"

    p_bare = Parse(
        "Villaggio, Haute-Savoie.",
        heading=["Haute-Savoie"],
        places=[Place("Villaggio", "Villaggio", "as_written", False)],
    )
    prom = _promote_bare_headings(p_bare)
    assert prom.heading == [] and [pl.text for pl in prom.places] == ["Villaggio", "Haute-Savoie"]
    p_ser = Parse("Flora Bohemica, Klattau.", heading=["Flora Bohemica"],
                  places=[Place("Klattau", "Klattau", "as_written", False)])
    assert _promote_bare_headings(p_ser) is p_ser

    # Unanchored garbled/doubtful weak match or <=3-letter fragment with unmatched words abstains.
    from georef.locate import Georeference, _abstain_unanchored_garbled
    from georef.locate.geometry import Point

    c_weak = Candidate(
        1, "Fictizio", "Fictizio", "fuzzy", 1, 44.0, 11.0, "P", "PPL", "IT", "05", "BO", None,
        False, context=2, fit=1,
    )
    p_weak = Parse("Fictizxo*.", places=[Place("Fictizxo*", "Fictizxo", "as_written", True)],
                   transcription_risk="high")
    g_weak = Georeference(
        label=p_weak.label, status="review", confidence="low", lat=44.0, lon=11.0, radius_m=1100,
        point=Point(44.0, 11.0, 1.1, "site", [c_weak], []),
        places=[("Fictizxo*", c_weak)],
    )
    _abstain_unanchored_garbled(g_weak, p_weak, None)
    assert g_weak.status == "abstained" and g_weak.lat is None and g_weak.confidence == "none"

    c_short = Candidate(
        2, "Zax", "Zax", "exact", 0, 45.5, 11.2, "P", "PPL", "IT", "20", "VI", None, False,
        context=2, fit=1,
    )
    p_short = Parse(
        "Zax e Qwertyx*.",
        places=[Place("Zax", "Zax", "as_written", False),
                Place("Qwertyx*", "Qwertyx", "as_written", True)],
        transcription_risk="high",
    )
    g_short = Georeference(
        label=p_short.label, status="review", confidence="low", lat=45.5, lon=11.2, radius_m=1100,
        point=Point(45.5, 11.2, 1.1, "site", [c_short], []),
        places=[("Zax", c_short), ("Qwertyx*", None)],
    )
    _abstain_unanchored_garbled(g_short, p_short, None)
    assert g_short.status == "abstained" and g_short.lat is None and g_short.confidence == "none"


@needs_italy
def test_vague_unanchored_tie_abstains_without_judge_and_pathway_preserves_judge(monkeypatch):
    def _opt(c: Candidate, score: float) -> LocalityOption:
        pt = geometry.Point(c.lat, c.lon, 1.1, [c], "place")
        return LocalityOption(c.name, [(c.name, c)], c.cc, c.lat, c.lon, 1.1,
                              (Combination([c], score, [score]), pt))

    cands = [
        _cand("Mulino Vecchio", 45.48, 9.20, fcode="PPLX", admin1="09", admin2="MI", gid=-1),
        _cand("Mulino Vecchio", 40.85, 14.27, fcode="PPLX", admin1="04", admin2="NA", gid=-2),
        _cand("Mulino Vecchio", 38.11, 13.36, fcode="PPLX", admin1="15", admin2="PA", gid=-3),
    ]
    opts = [_opt(c, 1.1 - i * 0.01) for i, c in enumerate(cands)]
    p_vague = _parse("Prati presso Mulino Vecchio", [("Mulino Vecchio", "Mulino Vecchio")])
    assert _is_unanchored_vague(p_vague, opts, frozenset()) is True
    p_anc = _parse(
        "Mulino Vecchio, Milano",
        [("Mulino Vecchio", "Mulino Vecchio"), ("Milano", "Milano")],
    )
    assert _is_unanchored_vague(p_anc, opts, frozenset()) is False

    # Judge decision is never overruled by downstream spelling/heading fallbacks.
    class _StubJudge:
        def ask_locality(self, label, options, **_kw):
            return LocalityVerdict(choice=options[0], confidence="high", reason="stub", asked=True)

    loc_j = Locator(use_judge=False)
    loc_j.judge = _StubJudge()
    p_close = Parse(
        "Flora dei Monti Sibillini e Regioni Limitrofe, Capriglia.",
        places=[Place("Capriglia", "Capriglia", "as_written", False)],
        heading=["Flora dei Monti Sibillini e Regioni Limitrofe"],
    )
    g_j, _, _, _ = loc_j._locate_standard(p_close)
    pw_j = g_j.to_dwc()["georeferencePathway"] or ""
    assert "judge_locality" in pw_j and "drop_lone_spelling" not in pw_j

    monkeypatch.setattr("georef.locate.retrieve", lambda *a, **kw: {"Mulino Vecchio": cands})
    g_ab = Locator(use_judge=False).locate(p_vague, collection="FI-MAR")
    assert g_ab.status == "abstained" and "vague_unanchored:abstained" in g_ab.pathway


def test_choose_ignores_elevation_and_penalizes_bare_osm_lcty_without_city_bias():
    muni = _cand("Valverde", 44.90, 7.20, fcode="PPLA3", admin1="12", admin2="TO", gid=1)
    muni.elevation = 900
    osm_node = _cand("Valverde", 44.60, 9.55, fclass="L", fcode="LCTY", admin1="05", admin2="PC",
                     gid=-1)
    osm_node.source = "osm"
    osm_node.source_id = "osm:node/999"
    osm_node.elevation = 1300
    # Unanchored: municipality cleanly beats bare OSM locality point regardless of elevation.
    ch = choose([[muni, osm_node]], elevation_m=1300.0)
    assert ch.best is not None and ch.best.chosen[0] is muni and not ch.close

    # Corroborated: when paired with an enclosing province, the OSM locality point still wins.
    prov_pc = _cand("Piacenza", 44.80, 9.60, fclass="A", fcode="ADM2", admin1="05", admin2="PC",
                    gid=2)
    ch_corrob = choose([[muni, osm_node], [prov_pc]], elevation_m=1300.0)
    assert ch_corrob.best is not None and ch_corrob.best.chosen[0] is osm_node

    # Zero big-city bias: rural commune (PPLA3) shares the same structural tier as a capital (PPLC).
    cap = _cand("Valverde", 41.90, 12.50, fcode="PPLC", admin1="07", admin2="RM", gid=3)
    assert abs(choose([[muni]]).best.score - choose([[cap]]).best.score) < 1e-9


def test_dataset_focus_controls_foreign_flag_and_language_hints():
    from georef.candidates.hints import Hints, parse_focus
    from georef.locate.route import is_foreign

    assert parse_focus("IT") == frozenset({"IT"})
    assert parse_focus("it, ch, at") == frozenset({"IT", "CH", "AT"})
    assert parse_focus("world") is None
    assert parse_focus(None) is None

    pt_ch = geometry.Point(46.95, 7.45, 5.0, [_cand("Bern", 46.95, 7.45, cc="CH", gid=1)], "place")
    pt_co = geometry.Point(4.61, -74.08, 5.0, [_cand("Bogota", 4.61, -74.08, cc="CO", gid=2)], "place")
    assert is_foreign(pt_ch, home=parse_focus("IT")) is True
    assert is_foreign(pt_ch, home=parse_focus("IT,CH,AT")) is False
    assert is_foreign(pt_co, home=parse_focus("IT,CH,AT")) is True
    assert is_foreign(pt_co, home=parse_focus("world")) is False

    # Worldwide focus suppresses European language bias on international French/Spanish prose.
    fr_world = Hints(
        heading=[],
        label="Forêt secondaire humide au bord de la rivière, altitude moyenne.",
        focus=None,
    )
    assert fr_world.strong() == {}
    fr_eu = Hints(
        heading=[],
        label="Forêt secondaire humide au bord de la rivière, altitude moyenne.",
        focus=frozenset({"IT"}),
    )
    assert "FR" in fr_eu.strong()


def test_series_heading_countries_override_repository_headers_and_support_historic_countries():
    from georef.candidates.hints import heading_countries, series_heading_countries

    # Series heading country overrides institutional repository header city/country.
    h_repo_plus_series = ("Herbarium Universitatis Exemplo (Bruxelles, Belgique)", "Flora of Kenya")
    assert series_heading_countries(h_repo_plus_series) == frozenset({"KE"})
    assert heading_countries(h_repo_plus_series) == frozenset({"KE"})

    # Historic country names in botanical series titles resolve via GeoNames (zero hardcoding).
    assert series_heading_countries(("Flora of Ceylon",)) == frozenset({"LK"})
    assert series_heading_countries(("Flora of South Africa",)) == frozenset({"ZA"})

    # Pure institutional repository header alone yields no false collecting country.
    assert heading_countries(("Herbarium Universitatis Exemplo (Bruxelles, Belgique)",)) == frozenset()


def test_world_focus_removes_unconfirmed_foreign_penalty_and_keeps_series_guard():
    # Worldwide focus clears geo.foreign and avoids Italy-centric 'unconfirmed foreign' flags,
    # while keeping general unit-missing elevation safety (non-IT labels never assume metres).
    p_co = Parse(
        "Colombia, Boyaca, near Qwertyxyz, 2400",
        places=[
            Place("Colombia", "Colombia", "as_written", False),
            Place("Boyaca", "Boyacá", "as_written", False),
            Place("Qwertyxyz", "Qwertyxyz", "as_written", False),
        ],
        elevations=[Elevation("2400", 2400, 2400, "", "single")],
    )
    g_world = Locator(use_judge=False, focus="world").locate(p_co)
    assert g_world.country == "CO"
    assert g_world.foreign is False
    assert not any("unconfirmed foreign" in r for r in g_world.reasons)
    assert g_world.elevation == (None, None)

    # Unambiguous botanical series country refuses a cross-continent homonym ('Mountain Hut' in
    # NZ on 'Flora of Kenya') rather than emitting a wrong country, while never overriding an
    # explicit border-region ADM1 ('Corse' on 'Flora Italica').
    p_series = Parse(
        "Flora of Kenya, Mountain Hut.",
        heading=["Flora of Kenya"],
        places=[Place("Mountain Hut", "Mountain Hut", "as_written", False)],
    )
    g_ab = Locator(use_judge=False, focus="world").locate(p_series)
    assert g_ab.status == "abstained"

    p_border = Parse(
        "Flora Italica, Corse.",
        heading=["Flora Italica"],
        places=[Place("Corse", "Corse", "as_written", False)],
    )
    g_border = Locator(use_judge=False, focus="IT").locate(p_border)
    assert g_border.country == "FR"
