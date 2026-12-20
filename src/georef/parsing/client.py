"""Talk to the model: an OpenAI-compatible endpoint, one label per call, cached on disk.

The pipeline never imports a model library. A local `mlx_lm.server` (or any server that
speaks the OpenAI chat API: llama.cpp, vLLM, LM Studio, a hosted provider) is reached
over HTTP. What is cached is the model's raw reply, keyed on the prompt fingerprint, the
model and the label, so a change to the validator re-validates without asking again and
a change to the prompt asks again.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from georef.parsing.prompt import Prompt

LOCAL_BASE_URL = "http://localhost:8080/v1"

#: Thinking OFF on every local call so the model returns JSON directly.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


@dataclass(frozen=True)
class Endpoint:
    name: str
    model: str
    base_url: str = LOCAL_BASE_URL
    api_key_env: str | None = None
    extra_body: dict = field(default_factory=lambda: dict(NO_THINKING))
    max_tokens: int = 2000


ENDPOINTS = {
    "gemma4": Endpoint("gemma4", "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"),
}
DEFAULT_ENDPOINT = "gemma4"


def endpoint(name: str | None = None) -> Endpoint:
    name = name or os.environ.get("GEOREF_MODEL") or DEFAULT_ENDPOINT
    if name not in ENDPOINTS:
        raise KeyError(f"unknown endpoint {name!r}; known: {', '.join(ENDPOINTS)}")
    ep = ENDPOINTS[name]
    model_override = (os.environ.get("GEOREF_MODEL_ID") or "").strip()
    base_override = (os.environ.get("GEOREF_BASE_URL") or "").strip()
    if model_override or base_override:
        ep = replace(
            ep,
            model=model_override or ep.model,
            base_url=base_override or ep.base_url,
        )
    return ep


def reachable(ep: Endpoint, timeout: float = 3.0) -> bool:
    """True when the server answers and lists `ep.model`.

    `mlx_lm.server` lists every model in the Hugging Face cache, not only the one it has
    loaded, and loads a listed model on the first request that names it. So this does not
    prove the model is the loaded one: asking for Qwen while Gemma is served loads a second
    large model beside the first. Serve the model you mean to ask first.
    """
    import urllib.request

    try:
        with urllib.request.urlopen(f"{ep.base_url}/models", timeout=timeout) as r:
            served = {m.get("id") for m in json.load(r).get("data", [])}
    except Exception:  # noqa: BLE001 - any failure means "not reachable"
        return False
    return ep.model in served


# --------------------------------------------------------------------------------------
# Reply packaging
# --------------------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def parse_reply(content: str | None) -> dict:
    """The JSON object out of a reply, however the model packaged it.

    Observed: markdown fences, prose before the object, a one-element list, a
    `{"records": [...]}` wrapper copied from an older prompt.
    """
    if not content or not content.strip():
        raise ValueError("empty reply (is thinking switched on?)")
    text = content.strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(text)
    except json.JSONDecodeError:
        starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
        if not starts:
            raise
        value, _ = decoder.raw_decode(text[min(starts):])
    if isinstance(value, dict) and isinstance(value.get("records"), list) and value["records"]:
        value = value["records"][0]
    if isinstance(value, list) and value and isinstance(value[0], dict):
        value = value[0]
    if not isinstance(value, dict):
        raise ValueError(f"reply is a {type(value).__name__}, not an object")
    return value


# --------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------


class ReplyCache:
    """Append-only JSONL of raw replies. One line per (prompt, model, label)."""

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self._entries: dict[str, str] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._entries[row["key"]] = row["content"]
                except (json.JSONDecodeError, KeyError):
                    continue

    @staticmethod
    def key(prompt: Prompt, model: str, label: str) -> str:
        blob = f"{prompt.fingerprint}\x00{model}\x00{label}"
        return hashlib.sha256(blob.encode()).hexdigest()[:20]

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, key: str, content: str, **meta) -> None:
        with self._lock:
            self._entries[key] = content
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "content": content, **meta},
                                       ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# The call
# --------------------------------------------------------------------------------------


def make_client(ep: Endpoint):
    from openai import OpenAI

    api_key = os.environ.get(ep.api_key_env, "") if ep.api_key_env else "local"
    return OpenAI(base_url=ep.base_url, api_key=api_key or "missing", timeout=600)


def ask(prompt: Prompt, label: str, ep: Endpoint, client=None) -> str:
    """The model's raw reply for one label. Raises on transport errors and truncation."""
    client = client or make_client(ep)
    kwargs: dict = {
        "model": ep.model,
        "temperature": 0,
        "max_tokens": ep.max_tokens,
        "messages": prompt.messages(label),
        "extra_body": ep.extra_body or None,
    }
    for attempt in range(3):
        response = client.chat.completions.create(**kwargs)
        if getattr(response, "choices", None):
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise ValueError(f"reply truncated at max_tokens={ep.max_tokens}")
            return choice.message.content or ""
        time.sleep(2.0 * (attempt + 1))
    raise ValueError("empty response choices after retries")


def timed_ask(prompt: Prompt, label: str, ep: Endpoint, client=None) -> tuple[str, float]:
    began = time.perf_counter()
    content = ask(prompt, label, ep, client)
    return content, time.perf_counter() - began
