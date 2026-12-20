"""Stage 4 (damaged-text) and Stage 5 (Latin/historical) recovery tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from georef.candidates import index
from georef.candidates.hints import Hints
from georef.candidates.judge import LocalityVerdict
from georef.candidates.retrieve import Candidate
from georef.locate import (
    Georeference,
    Locator,
    _abstain_unconfirmed_foreign,
    damaged,
    geometry,
    historical,
)
from georef.locate.extent import km_between
from georef.parsing.client import Endpoint, ReplyCache
from georef.parsing.schema import Parse, Place, Relation

needs_index = pytest.mark.skipif(not index.DATABASE.exists(), reason="no GeoNames index")


def _cand(gid: int, name: str, *, cc: str = "FR", fclass: str = "P", fcode: str = "PPL",
          method: str = "exact", lat: float = 45.0, lon: float = 5.0,
          admin1: str | None = "84") -> Candidate:
    return Candidate(
        gid, name, name, method, 0 if method == "exact" else 1,
        lat, lon, fclass, fcode, cc, admin1, None, None, False,
    )


class _FakeJudge:
    """Minimal Judge stub returning a canned JSON reply."""

    def __init__(self, reply: dict):
        self.endpoint = Endpoint("fake", "fake-gemma")
        self.cache = ReplyCache(None)
        self._content = json.dumps(reply, ensure_ascii=False)
        self.calls = 0
        self.historical_calls = 0

    def get_client(self):
        parent = self

        class _Completions:
            def create(self, **kwargs):
                parent.calls += 1
                msgs = kwargs.get("messages") or []
                sys_txt = " ".join(
                    str(m.get("content", "")) for m in msgs if m.get("role") == "system"
                )
                if "moderniz" in sys_txt.lower():
                    parent.historical_calls += 1
                msg = SimpleNamespace(content=parent._content)
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))

    def ask_locality(self, label, options, **kwargs):
        return LocalityVerdict(options[0] if options else None, "low", "fake", asked=True)


# --- Stage 4: Damaged-text recovery & foreign confirmation guard -------------------------


def test_damaged_infer_scope_uses_foreign_capital_and_empirical_prior():
    p_at = Parse(
        "Graz - Schlosberg*",
        places=[Place("Graz", "Graz", "as_written", False),
                Place("Schlosberg*", "Schlosberg", "as_written", True)],
        transcription_risk="medium",
    )
    graz = _cand(10, "Graz", cc="AT", fcode="PPLA", admin1="06", lat=47.07, lon=15.44)
    geo_at = Georeference(
        p_at.label, "review", lat=47.07, lon=15.44, radius_m=5000, country="AT", foreign=True,
        places=[("Graz", graz), ("Schlosberg*", None)],
        point=geometry.Point(47.07, 15.44, 5.0, [graz], "place"),
    )
    assert damaged._infer_scope(p_at, geo_at, Hints([], p_at.label, "FI-GEN"), "FI-GEN") == (
        "AT", "06"
    )

    p_emp = Parse("M.te Zyxwv*.", places=[Place("M.te Zyxwv*", "Monte Zyxwv", "as_written", True)])
    h_emp = Hints(label=p_emp.label, empirical_regions=(("IT", "16"),), empirical_label="Toscana")
    assert damaged._infer_scope(p_emp, Georeference(p_emp.label, "abstained"), h_emp, None) == (
        "IT", "16"
    )


def test_damaged_recovery_preserves_abstention_on_uninformative_stub(monkeypatch):
    # If route.decide() withholds coordinates (e.g. uncorroborated `!` fragment), damaged.recover
    # must NOT overwrite geo.status = "review" on an empty-coordinate record.
    p = Parse(
        "In o!etis Atticae ! Kalandri.",
        places=[Place("! Kalandri", "Kalandri", "as_written", True)],
        transcription_risk="high",
    )
    geo = Georeference(p.label, "abstained", places=[("! Kalandri", None)])
    hit = _cand(
        1, "Khalándrion", cc="GR", method="fuzzy-wide", lat=38.02, lon=23.80, admin1="ESYE31"
    )
    monkeypatch.setattr(damaged, "_infer_scope", lambda *a, **kw: ("GR", None))
    monkeypatch.setattr(damaged, "_wildcard_candidates", lambda *a, **kw: [])
    monkeypatch.setattr(damaged, "_wide_ocr_candidates", lambda *a, **kw: [hit])
    monkeypatch.setattr(
        damaged, "_ask_damaged", lambda *a, **kw: ({"! Kalandri": hit}, None, "guess"),
    )

    ok = damaged.recover(p, geo, _FakeJudge({}), Hints([], p.label), "FI-GEN", "", "", {})
    assert ok is False
    assert geo.status == "abstained" and geo.point is None and geo.lat is None


def test_abstain_unconfirmed_foreign_preserves_damaged_recovery_and_multi_place():
    # 1. Stage 4 damaged_recovery already routes to review and must not be deleted.
    p_dmg = Parse("Flora Alpin*, Am Kamm* bei Graz",
                  places=[Place("Kamm*", "Kamm", "as_written", True)], transcription_risk="high")
    site = _cand(1, "Kamm", cc="AT", method="fuzzy-wide", lat=47.1, lon=15.4)
    g_dmg = Georeference(
        p_dmg.label, "review", lat=site.lat, lon=site.lon, radius_m=1100, country="AT",
        foreign=True, path="damaged_recovery", places=[("Kamm*", site)],
        point=geometry.Point(site.lat, site.lon, 1.1, [site], "place"),
    )
    _abstain_unconfirmed_foreign(g_dmg, p_dmg, Hints([], p_dmg.label, "FI-GEN"))
    assert g_dmg.status == "review" and g_dmg.point is not None

    # 2. Two places in the same foreign country (one exact) confirm the country.
    p_two = Parse("Alpha to Beta, Dist.", places=[
        Place("Alpha", "Alpha", "as_written", False),
        Place("Beta", "Beta", "as_written", False),
        Place("Dist.", "Dist.", "as_written", False),
    ])
    a = _cand(1, "Alpha", cc="AU", method="fuzzy", lat=-34.5, lon=146.4)
    b = _cand(2, "Beta", cc="AU", method="exact", lat=-34.3, lon=146.0)
    g_two = Georeference(
        p_two.label, "review", lat=-34.4, lon=146.2, radius_m=30000, country="AU", foreign=True,
        places=[("Alpha", a), ("Beta", b), ("Dist.", None)],
        point=geometry.Point(-34.4, 146.2, 30.0, [a, b], "between"),
    )
    _abstain_unconfirmed_foreign(g_two, p_two, Hints([], p_two.label, "FI-GEN"))
    assert g_two.status == "review" and g_two.point is not None

    # 3. Lone damaged fuzzy foreign hit with no foreign support still abstains.
    p_bad = Parse("Xyzqrst* near Blah*", places=[
        Place("Xyzqrst*", "Xyzqrst", "as_written", True),
        Place("Blah*", "Blah", "as_written", True),
    ], transcription_risk="high")
    bogus = _cand(99, "Xyzq", cc="LK", method="fuzzy", lat=7.0, lon=80.0)
    g_bad = Georeference(
        p_bad.label, "review", lat=7.0, lon=80.0, radius_m=1100, country="LK", foreign=True,
        places=[("Xyzqrst*", bogus), ("Blah*", None)],
        point=geometry.Point(7.0, 80.0, 1.1, [bogus], "place"),
    )
    _abstain_unconfirmed_foreign(g_bad, p_bad, Hints([], p_bad.label, "FI-ECI"))
    assert g_bad.status == "abstained" and g_bad.point is None


def test_stage4_default_gate_blocks_fine_clean_and_vague_abstentions():
    p_clean = Parse(
        "Regio Alpha: Vallemont, Borgo Nuovo.",
        places=[
            Place("Regio Alpha", "Regio Alpha", "as_written", False),
            Place("Vallemont", "Vallemont", "as_written", False),
            Place("Borgo Nuovo", "Borgo Nuovo", "as_written", False),
        ],
    )
    reg = _cand(1, "Regio Alpha", cc="FR", fclass="A", fcode="ADM1", admin1="84")
    site = _cand(2, "Vallemont", cc="FR", fcode="PPL", admin1="84")

    # Coarse low/very_low (> 50 km) with unmatched -> eligible.
    g_coarse = Georeference(
        p_clean.label, "review", confidence="very_low", lat=45.0, lon=5.0, radius_m=120_000,
        places=[("Regio Alpha", reg), ("Vallemont", None), ("Borgo Nuovo", None)],
        point=geometry.Point(45.0, 5.0, 120.0, [reg], "place"),
    )
    assert damaged.should_recover(p_clean, g_coarse) is True

    # Fine low/very_low (<= 50 km) without damage -> NOT eligible (never downgrades fine sites).
    g_fine = Georeference(
        p_clean.label, "review", confidence="low", lat=45.0, lon=5.0, radius_m=8_000,
        places=[("Regio Alpha", reg), ("Vallemont", site), ("Borgo Nuovo", None)],
        point=geometry.Point(45.0, 5.0, 8.0, [site], "place"),
    )
    assert damaged.should_recover(p_clean, g_fine) is False

    # Accepted or medium coarse -> NOT eligible.
    g_med = Georeference(
        p_clean.label, "review", confidence="medium", lat=45.0, lon=5.0, radius_m=120_000,
        places=[("Regio Alpha", reg), ("Vallemont", None)],
        point=geometry.Point(45.0, 5.0, 120.0, [reg], "place"),
    )
    assert damaged.should_recover(p_clean, g_med) is False

    # Abstained with places -> eligible, unless deliberately abstained as vague_unanchored.
    g_abst = Georeference(p_clean.label, "abstained", places=[("Vallemont", None)])
    assert damaged.should_recover(p_clean, g_abst) is True
    g_vague = Georeference(
        p_clean.label, "abstained", places=[("Vallemont", None)],
        pathway=["vague_unanchored:abstained"],
    )
    assert damaged.should_recover(p_clean, g_vague) is False

    # Abstained with no parsed places -> NOT eligible.
    p_empty = Parse("In sylvis umbrosis.", places=[])
    assert damaged.should_recover(p_empty, Georeference(p_empty.label, "abstained")) is False


def test_stage4_low_promotion_and_country_centroid_rejection(monkeypatch):
    adm = _cand(10, "Nordlandia", cc="SE", fclass="A", fcode="ADM1", admin1="07",
                lat=63.0, lon=14.0)
    tight = Candidate(
        11, "Fjellby", "Fjellby", "fuzzy-wide", 1, 63.1, 14.1, "P", "PPL",
        "SE", "07", None, None, False, ocr_cost=0.5,
    )
    loose = Candidate(
        12, "Kaltberg", "Kaltberg", "fuzzy-wide", 3, 63.2, 14.2, "P", "PPL",
        "SE", "07", None, None, False, ocr_cost=3.0,
    )
    country = _cand(13, "Kingdom of Nord", cc="SE", fclass="A", fcode="PCLI", admin1="00",
                    lat=62.0, lon=15.0)

    # 1. Tight OCR match strictly inside resolved ADM1 -> review + low (normal priority).
    p1 = Parse("Nordlandia: Fjellbi.", places=[
        Place("Nordlandia", "Nordlandia", "as_written", False),
        Place("Fjellbi", "Fjellbi", "as_written", False),
    ])
    g1 = Georeference(
        p1.label, "review", confidence="very_low", lat=63.0, lon=14.0, radius_m=150_000,
        country="SE", places=[("Nordlandia", adm), ("Fjellbi", None)],
        point=geometry.Point(63.0, 14.0, 150.0, [adm], "place"),
    )
    monkeypatch.setattr(damaged, "_infer_scope", lambda *a, **kw: ("SE", "07"))
    monkeypatch.setattr(damaged, "_wide_ocr_candidates", lambda *a, **kw: [tight])
    monkeypatch.setattr(damaged, "_ask_damaged", lambda *a, **kw: ({"Fjellbi": tight}, None, "ok"))
    ok1 = damaged.recover(
        p1, g1, _FakeJudge({}), Hints([], p1.label, focus=None), "TEST", "", "", {},
    )
    assert ok1 is True and g1.status == "review" and g1.path == "damaged_recovery"
    assert g1.confidence == "low" and g1.review_priority == "normal"

    # 2. Loose OCR match (ocr_cost=3.0) inside ADM1 -> stays review + very_low (high priority).
    p2 = Parse("Nordlandia: Kellburg.", places=[
        Place("Nordlandia", "Nordlandia", "as_written", False),
        Place("Kellburg", "Kellburg", "as_written", False),
    ])
    g2 = Georeference(
        p2.label, "review", confidence="very_low", lat=63.0, lon=14.0, radius_m=150_000,
        country="SE", places=[("Nordlandia", adm), ("Kellburg", None)],
        point=geometry.Point(63.0, 14.0, 150.0, [adm], "place"),
    )
    monkeypatch.setattr(damaged, "_wide_ocr_candidates", lambda *a, **kw: [loose])
    monkeypatch.setattr(damaged, "_ask_damaged", lambda *a, **kw: ({"Kellburg": loose}, None, "ok"))
    ok2 = damaged.recover(
        p2, g2, _FakeJudge({}), Hints([], p2.label, focus=None), "TEST", "", "", {},
    )
    assert ok2 is True and g2.status == "review" and g2.confidence == "very_low"

    # 3. Bare country centroid on abstained label with unmatched finer place -> declined.
    p3 = Parse("Nord: Unknownvik.", places=[
        Place("Nord", "Nord", "as_written", False),
        Place("Unknownvik", "Unknownvik", "as_written", False),
    ])
    g3 = Georeference(p3.label, "abstained", places=[("Nord", None), ("Unknownvik", None)])
    monkeypatch.setattr(damaged, "_wide_ocr_candidates", lambda *a, **kw: [country])
    monkeypatch.setattr(
        damaged, "_ask_damaged", lambda *a, **kw: ({"Nord": country}, None, "cntry"),
    )
    ok3 = damaged.recover(
        p3, g3, _FakeJudge({}), Hints([], p3.label, focus=None), "TEST", "", "", {},
    )
    assert ok3 is False and g3.status == "abstained" and g3.point is None


# --- Stage 5: Latin & historical recovery signals & strict gating ------------------------


def test_historical_signal_detection_latin_romanization_and_exclusions():
    p_lat = Parse(
        "Cultus in horto Luxemburgensi.*",
        places=[Place("horto Luxemburgensi.*", "horto Luxemburgensi", "as_written", True)],
    )
    assert historical.detect_signals(p_lat, Hints([], p_lat.label)).has_latin

    for raw in ("Salisburgi.", "Aprutio.", "Amasiensis."):
        span = raw.rstrip(".")
        p = Parse(raw, places=[Place(span, span, "as_written", False)])
        assert historical.detect_signals(p, Hints([], p.label)).has_latin

    p_yr = Parse("Loco ignoto.", places=[Place("Loco ignoto", "Loco ignoto", "as_written", False)])
    h_yr = Hints([], p_yr.label)
    assert historical.detect_signals(p_yr, h_yr, date="1874-06").historical_year
    assert not historical.detect_signals(p_yr, h_yr, date="1998-06").historical_year

    p_rom = Parse("Prov. Hu-peh: Cia-yuen-Kou.", places=[
        Place("Prov. Hu-peh", "Prov. Hu-peh", "as_written", False),
        Place("Cia-yuen-Kou", "Cia-yuen-Kou", "as_written", False),
    ])
    assert historical.detect_signals(p_rom, Hints([], p_rom.label)).has_historical_shape

    p_gib = Parse("Xqzvbnw.", places=[Place("Xqzvbnw", "Xqzvbnw", "as_written", False)])
    assert not historical.detect_signals(p_gib, Hints([], p_gib.label)).any
    p_it = Parse("Norcia, Forche Canapine.", places=[
        Place("Norcia", "Norcia", "as_written", False),
        Place("Forche Canapine", "Forche Canapine", "as_written", False),
    ])
    assert not historical.detect_signals(p_it, Hints([], p_it.label), date="1995-07").any


@needs_index
def test_historical_disabled_by_default_and_never_touches_accepted_or_gibberish():
    fake = _FakeJudge({"modernizations": [{"span": "Salisburgi", "modern": ["Salzburg"],
                                           "country": "AT", "kind": "latin_inflection"}],
                       "country_hint": "AT", "reason": "Salzburg"})
    loc_def = Locator(use_judge=False)
    loc_def.judge = fake
    g_def = loc_def.locate(Parse("Salisburgi.", places=[Place("Salisburgi", "Salisburgi",
                                                              "as_written", False)]), date="1865")
    assert g_def.path != "historical_recovery" and fake.calls == 0

    loc_on = Locator(use_judge=False, use_historical=True)
    loc_on.judge = fake
    g_acc = loc_on.locate(Parse(
        "Flora Italica Exsiccata, Prov. di Treviso: Vittorio Veneto, in silvaticis apricis.",
        heading=["Flora Italica Exsiccata"],
        places=[Place("Prov. di Treviso", "Provincia di Treviso", "expanded", False),
                Place("Vittorio Veneto", "Vittorio Veneto", "as_written", False)],
    ), date="1905")
    assert g_acc.status == "accepted" and g_acc.path == "standard" and fake.calls == 0

    g_gib = loc_on.locate(Parse("Xqzvbnw.", places=[Place("Xqzvbnw", "Xqzvbnw",
                                                          "as_written", False)]))
    assert g_gib.status == "abstained" and fake.historical_calls == 0


@needs_index
def test_historical_never_overrides_fine_review_site_or_institution_header():
    loc = Locator(use_judge=False, use_historical=True)
    fake_fine = _FakeJudge({"modernizations": [{"span": "Etruria", "modern": ["Toscana"],
                                                "country": "IT", "kind": "latin_exonym"}],
                            "country_hint": "IT", "reason": "Tuscany"})
    loc.judge = fake_fine
    g_fine = loc.locate(Parse(
        "Flora Italica, Etruria: prope Possagno*, in pascuis.",
        heading=["Flora Italica"],
        places=[Place("Etruria", "Etruria", "as_written", False),
                Place("Possagno*", "Possagno", "as_written", True)],
        transcription_risk="medium",
    ), date="1890")
    assert g_fine.path == "standard" and g_fine.point.on[0].name == "Possagno"
    assert fake_fine.calls == 0

    fake_inst = _FakeJudge({"modernizations": [{"span": "Horti Patavini", "modern": ["Padova"],
                                                "country": "IT", "kind": "latin_name"}],
                            "country_hint": "IT", "reason": "header"})
    loc.judge = fake_inst
    g_inst = loc.locate(Parse(
        "Herbarium Horti Patavini, in sylvis ignotis.",
        heading=["Herbarium Horti Patavini"], places=[],
    ), date="1860")
    assert g_inst.status == "abstained" and g_inst.path == "standard"


@needs_index
def test_historical_blocks_herbarium_header_modern_ocr_and_heading_split():
    p_inst = Parse(
        "Herbarium Universitatis Bononiensis, Rocca Xqzvn*.",
        heading=["Herbarium Universitatis Bononiensis"],
        places=[Place("Rocca Xqzvn*", "Rocca Xqzvn", "as_written", True)],
    )
    assert not historical.detect_signals(p_inst, Hints(p_inst.heading, p_inst.label),
                                         date="1920").latin_heading

    loc = Locator(use_judge=False, use_historical=True)
    loc.judge = _FakeJudge({"modernizations": [{"span": "Zyxwvut*", "modern": ["Thailand"],
                                                "country": "TH", "kind": "historical_exonym"}],
                            "country_hint": "TH", "reason": "bogus"})
    g_garb = loc.locate(Parse(
        "Itinera Sarda, Zyxwvut*.", heading=["Itinera Sarda"],
        places=[Place("Zyxwvut*", "Zyxwvut", "as_written", True)], transcription_risk="high",
    ), date="1920")
    assert g_garb.path != "historical_recovery" and g_garb.country != "TH"

    loc.judge = _FakeJudge({"modernizations": [{"span": "M. Xqzvensis", "modern": ["Genova"],
                                                "country": "IT", "kind": "latin_exonym"}],
                            "country_hint": "IT", "reason": "wrong mainland"})
    g_split = loc.locate(Parse(
        "Itinera Sarda, M. Xqzvensis.", heading=["Itinera Sarda"],
        places=[Place("M. Xqzvensis", "Monte Xqzvensis", "as_written", False)],
    ), date="1890")
    assert g_split.path != "historical_recovery" and g_split.point.on[0].name == "Sardegna"


@needs_index
def test_historical_blocks_contradicting_series_country_and_double_hop_fuzzy():
    loc = Locator(use_judge=False, use_historical=True)
    p = Parse("In pascuis prope Xqzvbnwensis.",
              places=[Place("Xqzvbnwensis", "Xqzvbnwensis", "as_written", False)])

    # Double-hop fuzzy ('Varner' has no exact/core hit in IT) -> rejected.
    loc.judge = _FakeJudge({"modernizations": [{"span": "Xqzvbnwensis", "modern": ["Varner"],
                                                "country": "IT", "kind": "latin_inflection"}],
                            "country_hint": "IT", "reason": "double hop"})
    g1 = loc.locate(p, date="1880")
    assert g1.status == "abstained" and g1.path == "standard"

    # Country-less guess with no country anchor -> rejected.
    loc.judge = _FakeJudge({"modernizations": [{"span": "Xqzvbnwensis", "modern": ["Monterey"],
                                                "country": None, "kind": "historical_exonym"}],
                            "country_hint": None, "reason": "countryless"})
    g2 = loc.locate(p, date="1880")
    assert g2.status == "abstained" and g2.path == "standard"

    # Contradicting series heading country ('Flora Italica' vs HU) -> rejected.
    loc.judge = _FakeJudge({"modernizations": [{"span": "Xqzvbnwensis", "modern": ["Budapest"],
                                                "country": "HU", "kind": "historical_exonym"}],
                            "country_hint": "HU", "reason": "wrong country"})
    g3 = loc.locate(Parse(
        "Flora Italica, prope Xqzvbnwensis.", heading=["Flora Italica"],
        places=[Place("Xqzvbnwensis", "Xqzvbnwensis", "as_written", False)],
    ), date="1880")
    assert g3.status == "abstained" and g3.path == "standard"


@needs_index
def test_historical_hallucination_never_emits_coordinates():
    loc = Locator(use_judge=False, use_historical=True)
    loc.judge = _FakeJudge({"modernizations": [{
        "span": "Xqzvbnwensis", "modern": ["TotallyNonexistentCityXYZ999"],
        "country": "IT", "kind": "latin_name",
    }], "country_hint": "IT", "reason": "hallucination"})
    geo = loc.locate(Parse("In pascuis prope Xqzvbnwensis.",
                           places=[Place("Xqzvbnwensis", "Xqzvbnwensis", "as_written", False)]),
                     date="1850")
    assert geo.status == "abstained" and geo.lat is None and geo.path == "standard"


# --- Stage 5: Grounded end-to-end recoveries (real GeoNames index) -----------------------


@needs_index
def test_historical_recovers_horto_luxemburgensi():
    loc = Locator(use_judge=False, use_historical=True)
    loc.judge = _FakeJudge({"modernizations": [{
        "span": "horto Luxemburgensi.*", "modern": ["Jardin du Luxembourg"],
        "country": "FR", "kind": "latin_name",
    }], "country_hint": "FR", "reason": "Jardin du Luxembourg, Paris"})
    geo = loc.locate(Parse(
        "Cultus in horto Luxemburgensi.*",
        places=[Place("horto Luxemburgensi.*", "horto Luxemburgensi", "as_written", True)],
        transcription_risk="medium",
    ), date="1882")
    assert geo.path == "historical_recovery" and geo.status == "review" and geo.country == "FR"
    assert km_between(geo.lat, geo.lon, 48.8462, 2.3372) < 5.0
    assert "modernized Latin/historical" in (geo.to_dwc()["reviewReasons"] or "")


@needs_index
def test_historical_recovers_salisburgi():
    loc = Locator(use_judge=False, use_historical=True)
    loc.judge = _FakeJudge({"modernizations": [{
        "span": "Salisburgi", "modern": ["Salzburg"], "country": "AT", "kind": "latin_inflection",
    }], "country_hint": "AT", "reason": "Salzburg"})
    geo = loc.locate(Parse("Salisburgi.", places=[Place("Salisburgi", "Salisburgi",
                                                        "as_written", False)]), date="1865")
    assert geo.path == "historical_recovery" and geo.status == "review" and geo.country == "AT"
    assert km_between(geo.lat, geo.lon, 47.8095, 13.0550) <= geo.radius_m / 1000.0 + 1.0


@needs_index
def test_historical_recovers_puerto_de_santa_maria_with_relation():
    loc = Locator(use_judge=False, use_historical=True)
    loc.judge = _FakeJudge({"modernizations": [
        {"span": "oppidum Puerto de St. Maria.*", "modern": ["El Puerto de Santa María"],
         "country": "ES", "kind": "latin_name"},
        {"span": "castellum Santa Cataline", "modern": ["Castillo de Santa Catalina"],
         "country": "ES", "kind": "latin_name"},
    ], "country_hint": "ES", "reason": "Cádiz, Spain"})
    geo = loc.locate(Parse(
        "Iter hispanicum., prope castellum Santa Cataline prope oppidum Puerto de St. Maria.*",
        heading=["Iter hispanicum"],
        places=[
            Place("castellum Santa Cataline", "castellum Santa Cataline", "as_written", False),
            Place(
                "oppidum Puerto de St. Maria.*", "oppidum Puerto de St. Maria", "as_written", True
            ),
        ],
        relations=[Relation("prope oppidum Puerto de St. Maria.*", "near", "",
                            ["oppidum Puerto de St. Maria.*"], None, "", "")],
        transcription_risk="medium",
    ), date="1845")
    assert geo.path == "historical_recovery" and geo.status == "review" and geo.country == "ES"
    assert km_between(geo.lat, geo.lon, 36.5939, -6.2330) < 15.0


@needs_index
def test_historical_recovers_thae_pei_san_and_shen_si():
    loc = Locator(use_judge=False, use_historical=True)
    loc.judge = _FakeJudge({"modernizations": [
        {"span": "Monte Thae-pei-san", "modern": ["Taibai Shan"],
         "country": "CN", "kind": "old_romanization"},
        {"span": "Shen-si settentrionale", "modern": ["Shaanxi"],
         "country": "CN", "kind": "old_romanization"},
    ], "country_hint": "CN", "reason": "Taibai Shan in Shaanxi"})
    geo = loc.locate(Parse(
        "Dalle falde alla metà del Monte Thae-pei-san, Shen-si settentrionale (Cina).",
        places=[
            Place("Monte Thae-pei-san", "Monte Thae-pei-san", "as_written", False),
            Place("Shen-si settentrionale", "Shen-si settentrionale", "as_written", False),
            Place("Cina", "Cina", "as_written", False),
        ],
    ), date="1898")
    assert geo.path == "historical_recovery" and geo.status == "review" and geo.country == "CN"
    assert km_between(geo.lat, geo.lon, 33.955, 107.76) < 25.0 and geo.radius_m < 50_000
