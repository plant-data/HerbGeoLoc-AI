"""Block 2 tests: index invariants, fuzzy/OCR search, feature heads, retrieval, hints, judge."""

from __future__ import annotations

import pytest

from georef.candidates import features, hints, index, italy, judge, retrieve, search
from georef.candidates.hints import Hints
from georef.candidates.retrieve import Candidate
from georef.locate.choose import Combination
from georef.locate.geometry import Point

pytestmark = pytest.mark.skipif(
    not index.DATABASE.exists(),
    reason="no GeoNames index; run `uv run candidates-index --build`",
)
needs_italy = pytest.mark.skipif(
    not (index.DATABASE.exists() and italy.available()),
    reason="no Italy OSM/Wikidata index",
)


def _top(places, query):
    return retrieve.retrieve(places)[query][0]


# --- Index & search ----------------------------------------------------------------------


def test_population_is_not_in_the_index():
    cols = {r[0] for r in index.shared().execute("describe places").fetchall()}
    assert "population" not in cols
    assert "population" not in Candidate.__dataclass_fields__


def test_sql_folding_and_umlaut_exact_lookup():
    for text, key, key_de in (
        ("Ötztal", "otztal", "oetztal"),
        ("Castel  Nuovo", "castel nuovo", "castel nuovo"),
        ("Pian d'Ortica", "pian d ortica", "pian d ortica"),
        ("Straße", "strasse", "strasse"),
        ("Lun-san-huo", "lun san huo", "lun san huo"),
    ):
        assert index.query_keys([text]) == [(key, key_de)]
    assert search.exact(["oetztal"]) and search.exact(["otztal"])


def test_fuzzy_matches_brute_force_and_first_letter_edits():
    con = index.shared()
    for query in ("villa gantina", "gaugi"):
        k = search.edit_budget(len(query))
        brute = {r[0] for r in con.execute(
            f"select key from keys where len between {len(query) - k} and {len(query) + k} "
            f"and damerau_levenshtein(key, ?) between 1 and {k}", [query],
        ).fetchall()}
        assert {h.key for h in search.fuzzy(query)} == brute
    assert "lago del fusaro" in {h.key for h in search.fuzzy("mago del fusaro")}


def test_chunk_filter_budget_stays_selective():
    for length in range(1, 30):
        k = search.edit_budget(length)
        assert k == 0 or length + 2 - 4 * k >= 3


def test_hyphenated_compact_fuzzy_and_long_s_ocr_finds_shaanxi():
    assert search.ocr_distance("shenfi", "shensi") <= 0.4
    assert ("fuzzy", "shenfi") in retrieve.views("Shen-fi", "Shen-fi")
    res = retrieve.retrieve([("Shen-fi", "Shen-fi"), ("China", "China")])["Shen-fi"]
    assert any(c.name == "Shaanxi" and c.cc == "CN" and c.fcode == "ADM1" for c in res)


# --- Learned feature vocabulary & query views --------------------------------------------


def test_learned_feature_vocabulary_drops_modifiers_and_definite_article_su():
    v = features.vocabulary()
    assert "T" in v.first["monte"] and "H" in v.first["torrente"] and "H" in v.last["river"]
    assert "T" in v.first["passo"] and "T" in v.first["colle"]
    assert "san" not in v.first and "castel" not in v.connectives
    assert {"di", "del", "della", "de", "of"} <= v.connectives
    assert v.head_classes(["parma"]) == ()
    assert v.head_classes(["su", "sciusciu"]) == ()
    for bad in ("nora", "pirate", "holiday", "best", "hampton", "north", "south", "green"):
        assert bad not in v.first
    if italy.available():
        for it_good in ("fiume", "valle", "stagno", "golfo", "foresta", "isolotto"):
            assert it_good in v.first


def test_views_and_gazetteer_cores_cover_abbrevs_trims_and_bare_heads():
    for query, method, key in (
        ("Valle del Piave", "core", "piave"),
        ("fusaro", "core~", "fusaro"),
        ("Hungaria centralis", "trim", "hungaria"),
        ("Prov. Rio Negro.", "trim", "rio negro"),
        ("Gruppo del Monte Fema", "trim", "monte fema"),
        ("Promontorio di Nora", "trim", "nora"),
        ("Piè di Resegone", "core~", "resegone"),
        ("Crea", "extend", "crea"),
    ):
        assert (method, key) in retrieve.views(query, query)

    assert ("exact", "isola ruja") in retrieve.views("I. Ruja", "I. Ruja")
    assert ("exact", "isola monti") not in retrieve.views("I Monti", "I Monti")

    for word in ("Cala", "Capo", "Spiaggia"):
        assert {m for m, _ in retrieve.views(word)} == {"exact"}

    assert "lago del fusaro" in {h.key for h in search.cores(["fusaro"])["fusaro"]}
    assert "col du mont cenis" in {h.key for h in search.cores(["mont cenis"])["mont cenis"]}


@needs_italy
def test_spaceless_and_period_abbrevs_avoid_false_glues():
    res_vaso = retrieve.retrieve([("Valle Aso", "V. Aso")])["Valle Aso"]
    assert all(c.name != "Vaso" for c in res_vaso)

    res_rif = retrieve.retrieve([("Rif. Bolognola", "Rif. Bolognola")])["Rif. Bolognola"]
    assert res_rif and res_rif[0].name == "Bolognola" and res_rif[0].fclass in ("P", "A")


def test_single_letter_compass_and_country_extend_guards():
    r_frag = retrieve.retrieve([("P.", "P."), ("Merid.", "Merid."), ("Orientale", "Orientale")])
    assert r_frag["P."] == [] and r_frag["Merid."] == [] and r_frag["Orientale"] == []


def test_fuzzy_wide_rejects_short_anagram_but_keeps_ocr_split():
    vocab = features.vocabulary()
    assert retrieve._fuzzy_plausible("istmo", "sito", vocab, wide=True) is False
    assert retrieve._fuzzy_plausible("derm", "derna", vocab, wide=True) is True


# --- Context voting, ranking, and seats --------------------------------------------------


def test_retrieve_context_ranking_for_province_garble_country_and_self_vote():
    places_ms = [("MS", "MS"), ("Castello di Massa", "Castello di Massa")]
    assert _top(places_ms, "MS").geonameid == 3173767
    top_ms = _top(list(reversed(places_ms)), "Castello di Massa")
    assert (top_ms.name, top_ms.admin2) == ("Massa", "MS")

    assert _top([("Villa Gantina", "Villa Gantina"), ("Carnia", "Carnia")],
                "Villa Gantina").name == "Villa Santina"
    assert _top([("Argentina", "Argentina"), ("Sierra Grande", "Sierra Grande"),
                 ("Prov. Rio Negro.", "Prov. Rio Negro.")], "Argentina").fcode == "PCLI"
    assert _top([("Tripoli", "Tripoli"), ("Cirenaica", "Cirenaica")], "Tripoli").cc == "LY"
    assert _top([("Parma", "Parma")], "Parma").fcode != "RSTN"


def test_retrieve_blocks_core_roads_commercial_pois_and_preserves_foreign_seats():
    res_pyr = retrieve.retrieve([("Pyrénées", "Pyrénées")])["Pyrénées"]
    assert not any(c.fclass == "R" and c.method in ("core", "fuzzy-core") for c in res_pyr)

    res_picos = retrieve.retrieve([("Mtes Picos de Europa", "Mtes Picos de Europa")])[
        "Mtes Picos de Europa"
    ]
    assert not any(c.fcode == "HTL" for c in res_picos)

    cands = retrieve.retrieve(
        [("Monte Maggiore", "Monte Maggiore")],
        hints=Hints([], "Sulla vetta del Monte Maggiore", "FI-GEN"),
    )["Monte Maggiore"]
    assert any(c.cc == "HR" and c.method == "exact" for c in cands)


def test_microstate_ccs_detects_parish_scale_states():
    micro = retrieve._microstate_ccs()
    assert {"SM", "VA", "MC", "AD"} <= micro
    assert not ({"IT", "FR", "CH"} & micro)


# --- Series heading hints & judge rendering ----------------------------------------------


def test_heading_countries_prefers_phrases_resolves_latin_demonyms_and_skips_stopwords():
    assert hints.heading_countries(("National Herbarium of New South Wales",)) == frozenset({"AU"})
    assert hints.heading_countries(("The United States National Herbarium",)) == frozenset({"US"})
    assert hints.heading_countries(("Hautes-Pyrénées",)) == frozenset({"FR"})
    assert "TR" not in hints.heading_countries(("Plantæ Melitenses",))
    ccs_inst = hints.heading_countries(("Herbarium Universitatis Florentinæ",
                                        "Herbarium Centrale Italicum"))
    assert "GH" not in ccs_inst and "MN" not in ccs_inst

    for title, expected_cc in (
        ("Iter IV Hispanicum", "ES"),
        ("Flora Bosniaca", "BA"),
        ("Plantae Suecanae", "SE"),
        ("Flora Serbiaca", "RS"),
        ("Iter Albanicum", "AL"),
        ("Flora Germanica", "DE"),
        ("Flora Lusitanica", "PT"),
        ("Flora Hungarica", "HU"),
        ("Plantae Tripolitanae", "LY"),
        ("Flora Croatiae", "HR"),
    ):
        assert expected_cc in hints.heading_countries((title,)), title


def test_heading_places_extracts_series_features_demonyms_and_skips_directional_stopwords():
    assert hints.heading_places(("Flora dei Monti Sibillini e Regioni Limitrofe",)) == (
        "Monti Sibillini",
    )
    assert hints.heading_places(("Flora dei Sibillini e regioni limitrofe",)) == (
        "Monti Sibillini",
    )
    assert hints.heading_places(("Flora delle Alpi Apuane",)) == ("Alpi Apuane",)
    assert hints.heading_places(("Itinera Sarda",)) == ("Sardegna",)
    assert hints.heading_places(("Herbarium Sardoum",)) == ("Sardegna",)
    assert hints.heading_places(("Flora Ligurica",)) == ("Liguria",)
    assert hints.heading_places(("Flora Corsica",)) == ("Corse",)

    # Directional adjectives, institutional headers, country titles, and bare non-demonyms -> ()
    for skip in (
        "Iter orientale",
        "Iter occidentale",
        "Herbarium Universitatis Florentinae",
        "Herbarium Horti Botanici Patavini",
        "Herbarium Italica",
        "Flora Hungarica",
        "Flora March",
        "Flora Mediterranea",
        "Flora dei Monti e regioni limitrofe",
    ):
        assert hints.heading_places((skip,)) == (), skip


def test_ocr_damaged_series_heading_extracts_coarse_feature():
    assert hints.heading_places(("!lora delle Alpi Apuane",)) == ("Alpi Apuane",)
    assert hints.heading_places(("Flora delle Alpi Ap!ane",)) == ("Alpi Apuane",)
    assert hints.heading_places(("Herbarium Horti Bo! Florentini",)) == ()


def test_render_localities_enriches_missing_overture_admin_and_omits_elevation():
    c = Candidate(
        geonameid=-1, name="Giardino Sperimentale", matched="Giardino Sperimentale",
        method="exact", edits=0, lat=40.35, lon=18.17, fclass="P", fcode="PPLX",
        cc="IT", admin1=None, admin2=None, elevation=None, historic=False, source="overture",
    )
    pt = Point(lat=c.lat, lon=c.lon, radius_km=1.1, on=[c], how="place")
    combo = Combination(chosen=[c], score=1.1, parts=[1.1])
    opt = judge.LocalityOption(
        summary=c.name, places=[(c.name, c)], country="IT",
        lat=c.lat, lon=c.lon, radius_km=1.1, payload=(combo, pt),
    )
    rendered = judge.render_localities([opt])
    assert "Puglia" in rendered and "LE" in rendered
    assert "~" not in rendered and " m," not in rendered

    osm_lcty = Candidate(
        geonameid=-2, name="Localita Prova", matched="Localita Prova",
        method="exact", edits=0, lat=44.61, lon=9.54, fclass="L", fcode="LCTY",
        cc="IT", admin1="05", admin2="PC", elevation=None, historic=False,
        source="osm", source_id="osm:node/1",
    )
    pt2 = Point(lat=osm_lcty.lat, lon=osm_lcty.lon, radius_km=1.1, on=[osm_lcty], how="place")
    opt2 = judge.LocalityOption(
        summary=osm_lcty.name, places=[(osm_lcty.name, osm_lcty)], country="IT",
        lat=osm_lcty.lat, lon=osm_lcty.lon, radius_km=1.1,
        payload=(Combination(chosen=[osm_lcty], score=0.9, parts=[0.9]), pt2),
    )
    assert "OSM locality point" in judge.render_localities([opt2])


def test_describe_collection_distinguishes_mixed_vs_single_country():
    mixed = judge.describe_collection("FI-GEN")
    assert "mixed/international" in mixed and "do NOT assume" in mixed
    single = judge.describe_collection("FI-ECI")
    assert "mostly name" in single
