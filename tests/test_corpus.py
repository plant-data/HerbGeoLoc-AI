"""Stage 3 tests: cross-batch CorpusIndex self-calibration, lexicon safety, and rescue."""

from __future__ import annotations

import pytest

from georef.candidates import index, italy
from georef.candidates.hints import Hints
from georef.candidates.retrieve import Candidate
from georef.locate import Georeference, Locator, corpus
from georef.locate.extent import km_between
from georef.parsing.schema import Parse, Place

needs_index = pytest.mark.skipif(not index.DATABASE.exists(), reason="no GeoNames index")
needs_italy = pytest.mark.skipif(
    not (index.DATABASE.exists() and italy.available()),
    reason="no Italy OSM/Wikidata index",
)


def _mk_cand(name: str, lat: float, lon: float, *, gid: int, cc: str = "IT",
             admin1: str = "16", admin2: str = "FI", fclass: str = "P",
             fcode: str = "PPL") -> Candidate:
    return Candidate(
        geonameid=gid, name=name, matched=name, method="exact", edits=0,
        lat=lat, lon=lon, fclass=fclass, fcode=fcode, cc=cc,
        admin1=admin1, admin2=admin2, elevation=None, historic=False,
    )


def _mk_high_state(label: str, span: str, c: Candidate):
    p = Parse(label, places=[Place(span, span, "as_written", False)])
    pt = corpus.geometry._point_on(c)
    geo = Georeference(
        label=label, status="accepted", lat=c.lat, lon=c.lon, radius_m=1500,
        country=c.cc, foreign=(c.cc != "IT"), places=[(span, c)], point=pt,
        confidence="high",
    )
    return geo, p, Hints(label=label), {span: [c]}


def test_corpus_index_self_calibrates_regional_vs_global_datasets():
    conc = corpus.CorpusIndex()
    for i in range(24):
        c = _mk_cand(f"Borgo{i}", 43.7 + i * 0.01, 11.2, gid=100 + i, cc="IT", admin1="16")
        st = _mk_high_state(f"Toscana, Borgo{i}.", f"Borgo{i}", c)
        conc.add_record(st[0], st[1])
    c_fr = _mk_cand("Ajaccio", 41.92, 8.73, gid=999, cc="FR", admin1="94")
    st_fr = _mk_high_state("Corsica, Ajaccio.", "Ajaccio", c_fr)
    conc.add_record(st_fr[0], st_fr[1])
    prior = conc.active_prior()
    assert prior is not None and prior.regions == (("IT", "16"),) and prior.scope == "dataset"

    disp = corpus.CorpusIndex()
    regions = [("IT", "16"), ("FR", "94"), ("DE", "02"), ("AT", "05"), ("ES", "51"), ("CH", "ZH")]
    for i in range(30):
        cc, a1 = regions[i % len(regions)]
        c = _mk_cand(f"Town{i}", 45.0, 10.0, gid=200 + i, cc=cc, admin1=a1)
        st = _mk_high_state(f"Town{i}.", f"Town{i}", c)
        disp.add_record(st[0], st[1])
    assert disp.active_prior() is None


def test_corpus_index_merge_enables_cross_batch_lexicon_lookup():
    c_site = _mk_cand("Vallombrosa", 43.733, 11.556, gid=5001)
    b1 = corpus.CorpusIndex()
    for _ in range(5):
        st = _mk_high_state("Toscana, Vallombrosa.", "Vallombrosa", c_site)
        b1.add_record(st[0], st[1])

    b2 = corpus.CorpusIndex()
    c_other = _mk_cand("Reggello", 43.680, 11.530, gid=5002)
    st2 = _mk_high_state("Toscana, Reggello.", "Reggello", c_other)
    b2.add_record(st2[0], st2[1])

    merged = corpus.CorpusIndex()
    merged.merge(b1)
    merged.merge(b2)
    merged.build_keys()
    hits = merged.lookup("Vallonbrosa*")
    assert hits and hits[0].entry.candidate.name == "Vallombrosa"
    assert hits[0].entry.n_localities == 5


@needs_index
def test_corpus_lexicon_blocks_admin_core_head_conflict_and_shared_head_dilution():
    idx = corpus.CorpusIndex()
    entries = (
        _mk_cand("Punta Toscana", 42.90, 10.50, gid=7001, fclass="T", fcode="PT"),
        _mk_cand("Rio Valserena", 43.50, 11.20, gid=7002, fclass="H", fcode="STM"),
        _mk_cand("Monte Ferruccio", 43.60, 11.40, gid=7003, fclass="T", fcode="MT"),
        _mk_cand("Monte Bruni", 43.70, 11.30, gid=7004, fclass="T", fcode="MT"),
        _mk_cand("Brazil", 44.10, 11.10, gid=7005, cc="IT", fclass="P", fcode="PPL"),
        _mk_cand("Monte Settentrionale", 44.20, 11.20, gid=7006, fclass="T", fcode="MT"),
        _mk_cand("Porta Verona", 45.40, 10.90, gid=7007, fclass="L", fcode="LCTY"),
        _mk_cand("Insula Kaldera", 41.00, 10.00, gid=7008, fclass="T", fcode="ISL"),
    )
    for _ in range(5):
        for c in entries:
            st = _mk_high_state(f"{c.name}.", c.name, c)
            idx.add_record(st[0], st[1])
    idx.build_keys()

    assert idx.lookup("Toscana") == []
    assert idx.lookup("Spiaggia Valserena") == []
    assert idx.lookup("Monte Orti") == []
    assert idx.lookup("Brazil") == []
    assert idx.lookup("Settentrionale") == []
    assert idx.lookup("Verona") == []
    assert idx.lookup("Insula Walpera") == []
    hits = idx.lookup("M.te Ferrucio")
    assert hits and hits[0].entry.candidate.name == "Monte Ferruccio"


@needs_italy
def test_corpus_stage3_rescues_unresolved_garble_and_preserves_outside_region():
    items: list[tuple] = []
    for _ in range(15):
        items.append((
            Parse("Toscana - Reggello, Vallombrosa.", places=[
                Place("Toscana", "Toscana", "as_written", False),
                Place("Reggello", "Reggello", "as_written", False),
                Place("Vallombrosa", "Vallombrosa", "as_written", False),
            ]),
            "FI", "Collector A", "1950",
        ))
    for _ in range(10):
        items.append((
            Parse("Toscana - Pistoia, Cutigliano.", places=[
                Place("Toscana", "Toscana", "as_written", False),
                Place("Pistoia", "Pistoia", "as_written", False),
                Place("Cutigliano", "Cutigliano", "as_written", False),
            ]),
            "FI", "Collector A", "1950",
        ))
    idx_garb = len(items)
    items.append((
        Parse(
            "(Zone umide presso Xqzfoo)?, Vallonbrosa.*",
            places=[Place("Xqzfoo", "Xqzfoo", "as_written", False)],
            unresolved=["Vallonbrosa.*"],
            transcription_risk="high",
        ),
        "FI", "Collector A", "1950",
    ))
    idx_out = len(items)
    items.append((
        Parse("Sardegna - Dorgali, Cala Gonone.", places=[
            Place("Sardegna", "Sardegna", "as_written", False),
            Place("Dorgali", "Dorgali", "as_written", False),
            Place("Cala Gonone", "Cala Gonone", "as_written", False),
        ]),
        "FI", "Collector A", "1950",
    ))

    geos = Locator(use_judge=False).locate_batch(items, workers=1, use_corpus=True)
    g_garb = geos[idx_garb]
    assert g_garb.path == "corpus_recovery" and g_garb.status == "review"
    assert g_garb.point is not None and g_garb.point.on[0].name == "Vallombrosa"
    assert "corpus_recovery:lexicon" in g_garb.pathway

    g_out = geos[idx_out]
    assert g_out.status == "accepted" and g_out.path == "standard"
    assert km_between(g_out.lat, g_out.lon, 40.281, 9.630) < 5.0


def test_collector_date_itinerary_prior_and_safety_guards():
    idx = corpus.CorpusIndex()
    c_fvg = _mk_cand("Monte Bianco Test", 46.56, 13.25, fclass="T", fcode="MT",
                     admin1="06", admin2="UD", gid=9001)
    p_anc = Parse("Monte Bianco Test, Udine.",
                  places=[Place("Monte Bianco Test", "Monte Bianco Test", "as_written", False)])
    g_anc = Georeference(
        p_anc.label, status="accepted", confidence="high",
        places=[("Monte Bianco Test", c_fvg)],
        point=corpus.geometry.Point(c_fvg.lat, c_fvg.lon, 0.5, [c_fvg], "place"),
    )
    # Exact calendar date + collector order-invariant normalization ('Rossi A.' == 'A. Rossi').
    idx.add_record(g_anc, p_anc, collector="Rossi A.", date="1972-08-14")
    cd = idx.collector_date_prior("A. Rossi", "1972-08-14")
    assert cd is not None and cd[0].regions == (("IT", "06"),) and cd[0].scope == "collector_date"
    # Partial dates (year/month-only) and unknown collectors never trigger an itinerary prior.
    assert idx.collector_date_prior("A. Rossi", "1972-08") is None
    assert idx.collector_date_prior("unknown", "1972-08-14") is None

    # Unanchored single-place homonym 480 km away is eligible for Stage 3 rerun;
    # a nearby cross-border site (<80 km) or an explicitly anchored label is NOT.
    c_far = _mk_cand("Homonym", 44.91, 7.19, fcode="PPLA3", admin1="12", admin2="TO", gid=9002)
    p_far = Parse("Homonym.", places=[Place("Homonym", "Homonym", "as_written", False)])
    g_far = Georeference(
        p_far.label, status="accepted", confidence="high",
        places=[("Homonym", c_far)],
        point=corpus.geometry.Point(c_far.lat, c_far.lon, 5.0, [c_far], "place"),
    )
    assert corpus.should_rerun(p_far, g_far, corpus=idx, collector="A. Rossi", date="1972-08-14")

    c_near = _mk_cand("BorderSite", 46.60, 13.35, fcode="PPL", cc="AT", admin1="02", gid=9003)
    g_near = Georeference(
        "BorderSite.", status="accepted", confidence="high",
        places=[("BorderSite", c_near)],
        point=corpus.geometry.Point(c_near.lat, c_near.lon, 1.0, [c_near], "place"),
    )
    assert not corpus.should_rerun(
        Parse("BorderSite.", places=[Place("BorderSite", "BorderSite", "as_written", False)]),
        g_near, corpus=idx, collector="A. Rossi", date="1972-08-14",
    )

    c_prov = _mk_cand("Torino", 45.07, 7.68, fclass="A", fcode="ADM2", admin1="12", admin2="TO",
                      gid=9004)
    p_exp = Parse("Homonym, Torino.", places=[
        Place("Homonym", "Homonym", "as_written", False),
        Place("Torino", "Torino", "as_written", False),
    ])
    g_exp = Georeference(
        p_exp.label, status="accepted", confidence="high",
        places=[("Homonym", c_far), ("Torino", c_prov)],
        point=corpus.geometry.Point(c_far.lat, c_far.lon, 5.0, [c_far], "place"),
    )
    assert not corpus.should_rerun(
        p_exp, g_exp, corpus=idx, collector="A. Rossi", date="1972-08-14",
    )

    # `external_anchor=True` (Stage 3 collector-date / exact lexicon) lifts only the
    # "unanchored" very_low flag -> medium when clean, low when unmatched places remain,
    # while keeping genuine Rule 3 risky mechanics (e.g. extend) at very_low.
    c_core = _mk_cand("Passo Prova", 46.56, 13.27, fclass="T", fcode="PASS",
                      admin1="06", admin2="UD", gid=9005)
    c_core.method = "core"
    p_solo = Parse("Prova.", places=[Place("Prova", "Prova", "as_written", False)])
    g_solo = Georeference(
        p_solo.label, status="review", places=[("Prova", c_core)],
        point=corpus.geometry.Point(c_core.lat, c_core.lon, 0.6, [c_core], "place"),
    )
    corpus.route.decide(g_solo, p_solo, None, None, {"Prova": [c_core]}, external_anchor=True)
    assert g_solo.confidence == "high"  # Stage 3 then caps accepted/high to review/medium

    p_unm = Parse("Garbled, Prova.", places=[
        Place("Garbled", "Garbled", "as_written", False),
        Place("Prova", "Prova", "as_written", False),
    ])
    g_unm = Georeference(
        p_unm.label, status="review", places=[("Garbled", None), ("Prova", c_core)],
        point=corpus.geometry.Point(c_core.lat, c_core.lon, 3.6, [c_core], "place"),
    )
    corpus.route.decide(
        g_unm, p_unm, None, None, {"Garbled": [], "Prova": [c_core]}, external_anchor=True,
    )
    assert g_unm.confidence == "low"

    c_ext = _mk_cand("Passo Prova Extended", 46.56, 13.27, fclass="T", fcode="PASS",
                     admin1="06", admin2="UD", gid=9006)
    c_ext.method = "extend"
    g_ext = Georeference(
        p_solo.label, status="review", places=[("Prova", c_ext)],
        point=corpus.geometry.Point(c_ext.lat, c_ext.lon, 0.6, [c_ext], "place"),
    )
    corpus.route.decide(g_ext, p_solo, None, None, {"Prova": [c_ext]}, external_anchor=True)
    assert g_ext.confidence == "very_low"


def test_corpus_stage3_preserves_exact_cross_border_and_blocks_dispersed_homonyms(monkeypatch):
    # 1. Pass 3B: regional prior must never override an accepted/high exact match already
    #    corroborated by a series heading anchor, nor downgrade an exact site to a fuzzy match.
    prior = corpus.EmpiricalPrior(
        regions=(("IT", "10"), ("IT", "18")),
        label="Marche/Umbria",
        scope="dataset",
    )
    c_exact = _mk_cand("Cima Confine", 42.83, 13.15, gid=9101, cc="IT", admin1="07",
                       admin2="RI", fclass="T", fcode="PK")
    c_head = _mk_cand("Massiccio Test", 42.90, 13.22, gid=9102, cc="IT", admin1="10",
                      admin2=None, fclass="T", fcode="MTS")
    c_fuzzy = _mk_cand("Cima Confino", 42.90, 12.94, gid=9103, cc="IT", admin1="18",
                       admin2="PG", fclass="T", fcode="PK")
    c_fuzzy.method = "fuzzy"
    c_fuzzy.edits = 1

    class _StubLocator:
        focus = corpus.route.DEFAULT_FOCUS
        judge = None

        def _locate_standard(self, parse, **_kw):
            pt = corpus.geometry.Point(c_fuzzy.lat, c_fuzzy.lon, 0.6, [c_fuzzy], "place")
            g = Georeference(
                parse.label, status="review", lat=c_fuzzy.lat, lon=c_fuzzy.lon, radius_m=600,
                country="IT", places=[("Cima Confine", c_fuzzy)], point=pt, confidence="medium",
            )
            return g, parse, Hints(label=parse.label), {"Cima Confine": [c_fuzzy]}

    p_b = Parse("Massiccio Test, Cima Confine.",
                places=[Place("Cima Confine", "Cima Confine", "as_written", False)])
    g_corr = Georeference(
        p_b.label, status="accepted", confidence="high", lat=c_exact.lat, lon=c_exact.lon,
        radius_m=600, country="IT", places=[("Cima Confine", c_exact)],
        point=corpus.geometry.Point(c_exact.lat, c_exact.lon, 0.6, [c_exact], "place"),
        heading_anchors=[c_head],
    )
    assert corpus._recover_via_regional_prior(
        _StubLocator(), p_b, g_corr, Hints(label=p_b.label), corpus.CorpusIndex(),
        prior, False, "FI", "", "",
    ) is False
    # Even without a heading anchor (review/low), exact -> fuzzy downgrade must be rejected.
    g_uncorr = Georeference(
        p_b.label, status="review", confidence="low", lat=c_exact.lat, lon=c_exact.lon,
        radius_m=600, country="IT", places=[("Cima Confine", c_exact)],
        point=corpus.geometry.Point(c_exact.lat, c_exact.lon, 0.6, [c_exact], "place"),
    )
    assert corpus._recover_via_regional_prior(
        _StubLocator(), p_b, g_uncorr, Hints(label=p_b.label), corpus.CorpusIndex(),
        prior, False, "FI", "", "",
    ) is False

    # 2. Pass 3A on a dispersed dataset (no regional prior): reject multi-country exact homonyms
    #    on unanchored labels and reject uncorroborated cross-country jumps on located sites.
    idx = corpus.CorpusIndex()
    c_at = _mk_cand("NeustadtTest", 48.00, 16.23, gid=9201, cc="AT", admin1="03", admin2="306")
    for _ in range(4):
        st = _mk_high_state("Austria, NeustadtTest.", "NeustadtTest", c_at)
        idx.add_record(st[0], st[1])
    idx.build_keys()

    monkeypatch.setattr(
        corpus, "_exact_country_count",
        lambda name: 3 if "neustadt" in name.lower() else 1,
    )
    p_unanc = Parse("NeustadtTest: Waldtal.", places=[
        Place("NeustadtTest", "NeustadtTest", "as_written", False),
        Place("Waldtal", "Waldtal", "as_written", False),
    ])
    g_abs = Georeference(p_unanc.label, status="abstained", confidence="none")
    assert corpus._recover_via_lexicon(
        Locator(use_judge=False), p_unanc, g_abs, Hints(label=p_unanc.label),
        {}, idx, None, False, "FI", "", "",
    ) is False

    # Even if unique in GeoNames, an already-located DE site cannot jump to uncorroborated AT.
    monkeypatch.setattr(corpus, "_exact_country_count", lambda _name: 1)
    c_de = _mk_cand("WaldseeTest", 47.82, 8.18, gid=9202, cc="DE", admin1="01", admin2="083")
    c_de.method = "fuzzy"
    p_de = Parse("NeustadtTest: WaldseeTest.", places=[
        Place("NeustadtTest", "NeustadtTest", "as_written", False),
        Place("WaldseeTest", "WaldseeTest", "as_written", False),
    ])
    g_de = Georeference(
        p_de.label, status="review", confidence="very_low", lat=c_de.lat, lon=c_de.lon,
        radius_m=3000, country="DE", places=[("NeustadtTest", None), ("WaldseeTest", c_de)],
        point=corpus.geometry.Point(c_de.lat, c_de.lon, 3.0, [c_de], "place"),
    )
    assert corpus._recover_via_lexicon(
        Locator(use_judge=False), p_de, g_de, Hints(label=p_de.label),
        {"NeustadtTest": [], "WaldseeTest": [c_de]}, idx, None, False, "FI", "", "",
    ) is False
