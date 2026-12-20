"""Block 1 tests: grounding, validation, v6 prompt contract, client cache, and server caps."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from georef.parsing import Parser, client, ground, server, validate
from georef.parsing import prompt as _prompt
from georef.parsing.client import ENDPOINTS, parse_reply
from georef.parsing.schema import REPLY_SCHEMA

ROOT = Path(__file__).resolve().parents[1]

CHAMBERY = "Bellecombette près de Chambéry = Savoie = Bois, broussailles des coteaux."
TOR = ("DE L'EUROPE OCCIDENTALE ET DU BASSIN MÉDITERRANÉEN, Pomezia (Italie, Lazio), Roma, "
       "dunes pr`es de la mer `a Castel Porziano, 2 km au N de Tor Vaianica.")
SAMLAND = "Mycotheca germanica, Auf Blättern, Ostpreussen: Torfmoor bei Pokirben, Samland."
OETZ = "Alpi Retiche: nella Oetz - Tal, greti del fiume tra Solden e Langenfeld."
TRIPOLI = "Plantae Tripolitanae, Tripoli: Nel'Oasi a Sidi Mesri."
MILANO = ("561?, Coltivata nell'Orto botanico di Firenze da semi ovati dall'Orto botanico "
          "di Milano.")
CATRIA = ("Gruppo del M. Catria: pascoli al Pian d'Ortica, 1375–1400 m.s.m., suolo "
          "prevalentemente calcareo, humus da scarso a ± abbondante.")
BRENNER = "Bryotheca europæa, An einem Bache im Griesberg bei 7000, Brenner in Tyrol."
KUDAT = "Flora of North Borneo, Kudat, Timbang Batu, 32 miles S. of Kudat, 600 ft. a.s.l."
LABEL = "Cirenaica. Lamluda."
REPLY = json.dumps({
    "heading": [],
    "places": [{"text": "Cirenaica", "query": "Cirenaica"},
               {"text": "Lamluda", "query": "Lamluda"}],
    "origins": [], "habitat": [], "elevations": [], "relations": [], "unresolved": [],
})


def _empty(**fields) -> dict:
    record = {"heading": [], "places": [], "origins": [], "habitat": [], "elevations": [],
              "relations": [], "unresolved": []}
    record.update(fields)
    return record


class _FakeClient:
    def __init__(self, content=REPLY, finish_reason="stop", fail=None):
        self.calls: list[dict] = []
        self.content, self.finish_reason, self.fail = content, finish_reason, fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise self.fail
        msg = SimpleNamespace(content=self.content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason=self.finish_reason)]
        )


# --- Grounding ---------------------------------------------------------------------------


def test_find_span_grounds_accents_case_whole_word_and_trailing_star():
    for span, label, expected in (
        ("Chambéry", CHAMBERY, "Chambéry"),
        ("Chambery", CHAMBERY, "Chambéry"),
        ("CHAMBÉRY", CHAMBERY, "Chambéry"),
        ("Pres de Chambery", CHAMBERY, "près de Chambéry"),
        ("Ostpreußen", SAMLAND, "Ostpreussen"),
        ("Castel  Porziano", TOR, "Castel Porziano"),
        ("près de la mer", TOR, None),
        ("Grenoble", CHAMBERY, None),
        ("", CHAMBERY, None),
    ):
        assert ground.find_span(span, label) == expected

    assert ground.find_span("ora", "Torre di Ora, sopra Ora (BZ).") == "Ora"

    lbl_star = "Pascoli presso Monte Verdone.*"
    assert ground.find_span("Monte Verdone*", lbl_star) == "Monte Verdone.*"
    res_star = validate({"places": [{"text": "Monte Verdone*"}]}, lbl_star)
    assert res_star.places[0].text == "Monte Verdone.*" and res_star.places[0].doubtful is True
    res_plain = validate({"places": [{"text": "Monte Verdone"}]}, lbl_star)
    assert res_plain.places[0].text == "Monte Verdone" and res_plain.places[0].doubtful is False
    assert ground.find_span("Monte Verdone*", "Rocce sopra Monte Verdone, calcare.") == (
        "Monte Verdone"
    )


def test_doubt_marks_and_fold_language_neutral():
    label = "Chaumont*, Jura suisse, Bois des montagnes, 700-1100 mètres."
    assert ground.is_doubtful("Chaumont", label)
    assert ground.is_doubtful("Herba!ium", "Herba!ium Universitati Senensis")
    assert not ground.is_doubtful("Jura suisse", label)
    assert ground.fold("  Bryotheca  europæa ") == "bryotheca europaea"
    assert ground.fold("Österreich") == "osterreich"
    assert ground.fold("Œuvres") == "oeuvres"


def test_classify_query_expands_corrects_and_rejects_other_places():
    cases = (
        ("Gaugi*", "Gaugi", "as_written"),
        ("M. Catria", "Monte Catria", "expanded"),
        ("Torr. Maggio", "Torrente Maggio", "expanded"),
        ("Porto S. Stefano", "Porto Santo Stefano", "expanded"),
        ("V. di Racines", "Val di Racines", "expanded"),
        ("Mt. Debasien", "Mount Debasien", "expanded"),
        ("Prov. di Chieti", "Provincia di Chieti", "expanded"),
        ("Puerto de St. Maria", "Puerto de Santa Maria", "expanded"),
        ("Arqua Tetrarca", "Arquà Petrarca", "corrected"),
        ("Herba!ium", "Herbarium", "corrected"),
        ("Torr. Magio", "Torrente Maggio", "corrected"),
        ("Helsingfors", "Helsinki", "rejected"),
        ("Shen-si", "Shaanxi", "rejected"),
        ("Ragusa", "Dubrovnik", "rejected"),
        ("M. Catria", "Monte Cucco", "rejected"),
    )
    for text, query, expected in cases:
        assert ground.classify_query(text, query) == expected, (text, query)


def test_number_written_validates_ranges_fractions_and_rejects_invented():
    cases = (
        (1375, "1375–1400 m.s.m.", True),
        (1400, "1375–1400 m.s.m.", True),
        (2400, "2,400 ft. a. s. l.", True),
        (700, "7-800 m", True),
        (5.5, "5½ Miles from Ranau", True),
        (1.5, "1,5 km", True),
        (900, "q. 900-1000", True),
        (1000, "alt. 350 - 500m.", False),
        (None, "anything", True),
    )
    for val, span, ok in cases:
        assert ground.number_written(val, span) is ok, (val, span)


# --- Validation & reply parsing ----------------------------------------------------------


def test_validate_drops_ungrounded_places_and_heading_substrings():
    res = validate(_empty(places=[{"text": "Sölden", "query": "Sölden"},
                                  {"text": "Ötztal", "query": "Ötztal"}]), OETZ)
    assert res.place_texts() == ["Solden"]
    assert any("'Ötztal' is not in the label" in d for d in res.dropped)

    res2 = validate(_empty(heading=["Plantae Tripolitanae"],
                           places=["Tripolitanae", "Tripoli", "Sidi Mesri"]), TRIPOLI)
    assert res2.place_texts() == ["Tripoli", "Sidi Mesri"]
    assert any("inside the heading" in d for d in res2.dropped)

    res3 = validate(_empty(heading=["Flora Ligustica"], places=["Liguria", "Genova"]),
                    "Flora Ligustica, Liguria: Genova.")
    assert res3.place_texts() == ["Liguria", "Genova"]


def test_validate_splits_parenthetical_units_and_derives_reading_and_doubt():
    for label, places, expected in (
        ("Ulignano (PI), 440m.", ["Ulignano", "(PI)"], ["Ulignano", "PI"]),
        ("Herbarium Universitatis Senensis, al Castello di Massa (MS).",
         ["Castello di Massa (MS)", "MS"], ["Castello di Massa", "MS"]),
        ("Sella di Borgo V. (TN) sponde del Torr. Maggio.*",
         ["Sella di Borgo V. (TN)", "Torr. Maggio.*"],
         ["Sella di Borgo V.", "TN", "Torr. Maggio.*"]),
    ):
        assert validate(_empty(places=places), label).place_texts() == expected

    lbl = "Sella di Borgo V. (TN) sponde del Torr. Maggio.*"
    r1 = validate(_empty(places=[{"text": "Torr. Maggio", "query": "Torrente Maggio"}]), lbl)
    assert (r1.places[0].reading, r1.places[0].doubtful) == ("expanded", False)
    r2 = validate(_empty(places=[{"text": "Torr. Maggio.*", "query": "Torrente Maggio*"}]), lbl)
    assert (r2.places[0].query, r2.places[0].doubtful) == ("Torrente Maggio", True)

    r3 = validate(_empty(places=["Kudat", "Timbang Batu"]), KUDAT)
    assert [(p.text, p.query, p.reading) for p in r3.places] == [
        ("Kudat", "Kudat", "as_written"), ("Timbang Batu", "Timbang Batu", "as_written")
    ]


def test_validate_refuses_query_naming_another_place_and_keeps_origins_separate():
    res = validate(_empty(places=[{"text": "M. Catria", "query": "Monte Cucco"}]), CATRIA)
    assert (res.places[0].query, res.places[0].reading) == ("M. Catria", "as_written")
    assert any("names another place" in d for d in res.dropped)

    res2 = validate(_empty(places=["Orto botanico di Firenze", "Orto botanico di Milano"],
                           origins=["Orto botanico di Milano"]), MILANO)
    assert res2.place_texts() == ["Orto botanico di Firenze"]
    assert res2.origins == ["Orto botanico di Milano"]


def test_validate_elevations_require_written_numbers_and_units():
    good = {"text": "1375–1400 m.s.m.", "min": 1375, "max": 1400, "unit": "m.s.m.",
            "qualifier": "range"}
    assert len(validate(_empty(elevations=[good]), CATRIA).elevations) == 1
    assert validate(_empty(elevations=[{**good, "min": 1300}]), CATRIA).elevations == []

    rev = {**good, "min": 1400, "max": 1375}
    e_rev = validate(_empty(elevations=[rev]), CATRIA).elevations[0]
    assert (e_rev.min, e_rev.max) == (1375, 1400)

    assumed = {"text": "bei 7000", "min": 7000, "max": 7000, "unit": "m", "qualifier": "single"}
    res_b = validate(_empty(elevations=[assumed]), BRENNER)
    assert res_b.elevations[0].unit == ""
    assert any("unit 'm' is not written" in d for d in res_b.dropped)

    wide = validate(
        _empty(elevations=[{"text": "380.*", "min": 380, "max": 380, "unit": "m.",
                            "qualifier": "single"}]),
        "Nel torrente Degaus presso Villa Gantina (Carnia) a m. 380.*",
    ).elevations[0]
    assert (wide.text, wide.unit) == ("m. 380.*", "m.")
    wide_nodot = validate(
        _empty(elevations=[{"text": "623", "min": 623, "max": 623, "unit": "m",
                            "qualifier": "single"}]),
        "Surpierre, bord des roches, m. 623.",
    ).elevations[0]
    assert (wide_nodot.text, wide_nodot.unit) == ("m. 623", "m")


def test_validate_relations_add_missing_anchors_and_drop_invalid():
    res = validate(_empty(places=["Solden"], relations=[{
        "text": "tra Solden e Langenfeld", "kind": "between", "subject": "",
        "anchors": ["Solden", "Langenfeld"], "distance": None, "unit": "", "direction": "",
    }]), OETZ)
    assert res.place_texts() == ["Solden", "Langenfeld"]
    assert res.relations[0].anchors == ["Solden", "Langenfeld"]

    rel = validate(_empty(places=["Kudat"], relations=[{
        "text": "32 miles S. of Kudat", "kind": "offset", "subject": "",
        "anchors": ["Kudat"], "distance": 30, "unit": "miles", "direction": "south",
    }]), KUDAT).relations[0]
    assert (rel.distance, rel.unit, rel.direction) == (None, "miles", "")

    bad = validate(_empty(relations=[
        {"text": "tra Solden e Langenfeld", "kind": "betwixt", "anchors": ["Solden"]},
        {"text": "greti del fiume", "kind": "along", "anchors": ["fiume Inn"]},
    ]), OETZ)
    assert bad.relations == [] and len(bad.dropped) == 3

    # Ecological phrases already in habitat must never be promoted to places via relation anchors.
    eco = validate(_empty(
        places=["Ober- bayern"],
        habitat=["zwischen Moosen und Farnen"],
        relations=[{"text": "zwischen Moosen und Farnen", "kind": "between",
                    "anchors": ["Moosen", "Farnen"]}],
    ), "Deutschland: Ober- bayern, zwischen Moosen und Farnen.")
    assert eco.place_texts() == ["Ober- bayern"]
    assert eco.relations == []
    # Hyphen-space OCR variation snaps back to exact label characters.
    assert ground.find_span("Oberbayern", "Oberbayern") == "Oberbayern"
    assert ground.find_span("Böhmisch-Leipa", "bei Böhmisch- Leipa, Felsen.") == "Böhmisch- Leipa"


def test_validate_handles_garbage_and_transcription_risk():
    res = validate({"places": [None, 3, {"text": None}, {"query": "x"}],
                    "elevations": "high", "relations": [None], "heading": 7}, OETZ)
    assert res.places == [] and res.elevations == [] and res.relations == []
    for raw, expected in (("high", "high"), (" Medium ", "medium"),
                          ("very high", None), (None, None)):
        assert validate(_empty(transcription_risk=raw), OETZ).transcription_risk == expected


def test_parse_reply_forgiving_packaging_and_raises_on_unreadable():
    for content in (
        '{"places": ["Tripoli"]}',
        '```json\n{"places": ["Tripoli"]}\n```',
        'Here is the JSON:\n{"places": ["Tripoli"]}',
        '[{"places": ["Tripoli"]}]',
        '{"records": [{"id": 0, "places": ["Tripoli"]}]}',
    ):
        assert validate(parse_reply(content), TRIPOLI).place_texts() == ["Tripoli"]
    for bad in ("", None, "no json here", '"just a string"'):
        with pytest.raises((ValueError, TypeError)):
            parse_reply(bad)


# --- Prompt contract, zero leakage, and Parser client ------------------------------------


def test_prompt_v6_contract_prefix_stability_and_fingerprint():
    p = _prompt.load()
    assert p.version == "v7" and _prompt.versions() == ["v6", "v7"]
    for ver in _prompt.versions():
        pv = _prompt.load(ver)
        for key in REPLY_SCHEMA["required"]:
            assert f'"{key}"' in pv.system, f"prompt {ver} missing {key!r}"
    messages = p.messages(LABEL)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == f"Label: {LABEL}"
    assert p.messages("Peru.")[0] == p.messages("Trentino.")[0]
    edited = _prompt.Prompt(p.version, p.system + " ", p.user)
    assert edited.fingerprint != p.fingerprint


def test_v6_prompt_examples_validate_cleanly_and_do_not_leak_benchmark():
    for ver in _prompt.versions():
        p = _prompt.load(ver)
        blocks = re.findall(r"Label:\s*(.+?)\n(\{.+?\})(?:\n|$)", p.system)
        assert len(blocks) >= 8, f"{ver} has too few examples"
        for lbl, raw_json in blocks:
            reply = json.loads(raw_json)
            res = validate(reply, lbl)
            assert res.ok and res.dropped == [], f"{ver} example failed: {lbl!r} -> {res.dropped}"

    bench_files = sorted((ROOT / "benchmark").glob("*.csv"))
    if bench_files:
        all_prompts = ground.fold("\n".join(
            f.read_text(encoding="utf-8")
            for f in (ROOT / "src" / "georef").rglob("prompts/**/*.md")
        ))
        for bench in bench_files:
            with bench.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    lbl_f = ground.fold(row.get("verbatimLocality", ""))
                    if len(lbl_f) >= 20:
                        rid = row.get("id") or row.get("benchmark_id") or ""
                        assert lbl_f not in all_prompts, f"benchmark leaked into prompt: {rid}"


def test_parser_request_is_deterministic_thinking_off_and_cached(tmp_path):
    cache = tmp_path / "replies.jsonl"
    fake = _FakeClient()
    first = Parser("gemma4", cache=cache, client=fake).parse(LABEL)
    again = Parser("gemma4", cache=cache, client=fake).parse(LABEL)
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["model"] == ENDPOINTS["gemma4"].model
    assert call["temperature"] == 0
    assert call["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert (first.cached, again.cached) == (False, True)
    assert first.place_texts() == again.place_texts() == ["Cirenaica", "Lamluda"]


def test_parser_errors_and_empty_label_never_raise(tmp_path):
    fake_empty = _FakeClient()
    assert Parser("gemma4", client=fake_empty).parse("   ").error == "empty label"
    assert fake_empty.calls == []

    for fake, err in (
        (_FakeClient(finish_reason="length"), "truncated"),
        (_FakeClient(fail=ConnectionError("refused")), "call failed"),
        (_FakeClient(content=""), "unreadable reply"),
        (_FakeClient(content="I cannot help with that."), "unreadable reply"),
    ):
        cache = tmp_path / f"{err.replace(' ', '_')}.jsonl"
        res = Parser("gemma4", cache=cache, client=fake).parse(LABEL)
        assert not res.ok and err in (res.error or "") and res.places == []
        assert not cache.exists() or err not in cache.read_text()


# --- Local mlx_lm.server OOM-cap enforcement ---------------------------------------------


def test_server_parses_flags_and_detects_mlx_server():
    assert server.parse_cache_size("mlx_lm.server --model foo --port 8080") is None
    assert server.parse_cache_size("mlx_lm.server --prompt-cache-size 3") == 3
    assert server.parse_cache_size("mlx_lm.server --prompt-cache-size=2") == 2
    assert server.is_mlx_server("/Users/x/.local/bin/mlx_lm.server --port 8080")
    assert server.is_mlx_server("python3 /lib/mlx_lm/server.py --port 8080")
    assert not server.is_mlx_server("/Applications/LM Studio.app/Contents/MacOS/lms")


def test_server_keeps_compliant_and_ignores_non_mlx(monkeypatch):
    ep = client.Endpoint("gemma4", "test-model", base_url="http://localhost:8080/v1")
    stopped: list[int] = []
    monkeypatch.setattr(server, "_stop_pids", lambda pids, port: stopped.extend(pids))
    monkeypatch.setattr(client, "reachable", lambda e, timeout=5.0: True)

    monkeypatch.setattr(server, "_listening_pids", lambda port: [12345])
    monkeypatch.setattr(
        server, "_cmdline",
        lambda pid: (
            "mlx_lm.server --model test-model --port 8080 "
            "--prompt-cache-size 3 --prompt-cache-bytes 2147483648 "
            "--prompt-concurrency 1 --decode-concurrency 4"
        ),
    )
    assert server.ensure_mlx_server(ep, max_prompt_cache_size=3) is False
    assert stopped == []

    monkeypatch.setattr(server, "_cmdline", lambda pid: "/opt/vllm/server --port 8080")
    assert server.ensure_mlx_server(ep, max_prompt_cache_size=3) is False
    assert stopped == []

    # Minimal Linux/Colab container without lsof: reachable server must not trigger MLX launch.
    monkeypatch.setattr(server, "_listening_pids", lambda port: [])
    assert server.ensure_mlx_server(ep, max_prompt_cache_size=3) is False
    assert stopped == []

    # Environment overrides for external OpenAI-compatible servers (e.g. vLLM on CUDA).
    monkeypatch.setenv("GEOREF_MODEL_ID", "google/gemma-4-26B-A4B-it")
    monkeypatch.setenv("GEOREF_BASE_URL", "http://localhost:8000/v1")
    ep_override = client.endpoint()
    assert ep_override.model == "google/gemma-4-26B-A4B-it"
    assert ep_override.base_url == "http://localhost:8000/v1"


def test_server_restarts_uncapped_or_mismatched_mlx_server(monkeypatch, tmp_path):
    ep = client.Endpoint("gemma4", "test-model", base_url="http://localhost:8080/v1")
    stopped: list[int] = []
    launched: list[list[str]] = []
    monkeypatch.setattr(server, "_listening_pids", lambda port: [99999])
    monkeypatch.setattr(server, "_stop_pids", lambda pids, port: stopped.extend(pids))
    monkeypatch.setattr(server, "_find_mlx_binary", lambda: "/usr/local/bin/mlx_lm.server")
    monkeypatch.setattr(server.subprocess, "Popen", lambda cmd, **kw: launched.append(cmd))
    monkeypatch.setattr(client, "reachable", lambda e, timeout=3.0: True)

    monkeypatch.setattr(server, "_cmdline", lambda pid: "mlx_lm.server --model test-model")
    assert server.ensure_mlx_server(ep, max_prompt_cache_size=3, log_path=tmp_path / "a.log")
    assert stopped == [99999]
    assert "--prompt-cache-size" in launched[0] and "--prompt-concurrency" in launched[0]

    monkeypatch.setattr(
        server, "_cmdline",
        lambda pid: (
            "mlx_lm.server --prompt-cache-size 3 --prompt-cache-bytes 1073741824 "
            "--prompt-concurrency 2 --decode-concurrency 1"
        ),
    )
    assert server.ensure_mlx_server(ep, max_prompt_cache_size=3, log_path=tmp_path / "b.log")
    assert launched[1][launched[1].index("--prompt-cache-bytes") + 1] == str(
        server.DEFAULT_PROMPT_CACHE_BYTES
    )
