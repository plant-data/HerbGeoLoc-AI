"""Block 1: parse a label's locality text into places, habitat, elevations and relations.

    from georef.parsing import Parser
    parser = Parser()                      # gemma4 on localhost:8080, prompt v6
    result = parser.parse("Gola del Furlo, M. Pietralata*, 900 m.")
    result.places[1].query                 # "Monte Pietralata"

No normalisation runs before the model: the label goes in as written, and everything an
earlier pipeline did with curated dictionaries (series titles, abbreviations, garbles) is
the model's reading, checked character by character against the label afterwards.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from georef.parsing import client as _client
from georef.parsing import prompt as _prompt
from georef.parsing.schema import Elevation, Parse, Place, Relation
from georef.parsing.validate import validate

__all__ = ["Elevation", "Parse", "Parser", "Place", "Relation", "validate"]


class Parser:
    def __init__(self, endpoint: str | _client.Endpoint | None = None,
                 prompt_version: str = _prompt.DEFAULT_VERSION,
                 cache: Path | str | None = None, client=None):
        self.endpoint = (endpoint if isinstance(endpoint, _client.Endpoint)
                         else _client.endpoint(endpoint))
        self.prompt = _prompt.load(prompt_version)
        self.cache = _client.ReplyCache(cache)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = _client.make_client(self.endpoint)
        return self._client

    def parse(self, label: str) -> Parse:
        label = label.strip()
        stamp = {"model": self.endpoint.model, "prompt": self.prompt.version}
        if not label:
            return Parse(label=label, error="empty label", **stamp)
        key = self.cache.key(self.prompt, self.endpoint.model, label)
        content, seconds, cached = self.cache.get(key), None, True
        if content is None:
            import os

            raw_fb = os.environ.get("GEOREF_PARSE_CACHE_MODELS", "")
            for fb_model in (m.strip() for m in raw_fb.split(",") if m.strip()):
                fb_content = self.cache.get(self.cache.key(self.prompt, fb_model, label))
                if fb_content is not None:
                    content = fb_content
                    stamp["model"] = fb_model
                    break
        if content is None:
            cached = False
            try:
                content, seconds = _client.timed_ask(self.prompt, label, self.endpoint,
                                                     self.client)
            except Exception as exc:  # noqa: BLE001 - one label must not end a run
                return Parse(label=label, error=f"call failed: {exc}"[:300], **stamp)
        try:
            record = _client.parse_reply(content)
        except (ValueError, TypeError) as exc:
            return Parse(label=label, error=f"unreadable reply: {exc}"[:300],
                         seconds=seconds, cached=cached, **stamp)
        if not cached:
            self.cache.put(key, content, label=label, seconds=round(seconds or 0, 2), **stamp)
        result = validate(record, label)
        result.model, result.prompt = stamp["model"], stamp["prompt"]
        result.seconds, result.cached = seconds, cached
        return result

    def parse_many(self, labels: Iterable[str]) -> list[Parse]:
        return [self.parse(label) for label in labels]
