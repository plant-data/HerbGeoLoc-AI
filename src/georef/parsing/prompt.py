"""The parse prompt: a versioned folder of text files, never Python constants.

`prompts/<version>/system.md` is the system message (rules and examples, the same bytes
for every label, so the server caches it as a prefix) and `user.md` the template the label
is put into. A new version is a copied folder, edited.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib import resources

from georef.parsing.schema import REPLY_SCHEMA

DEFAULT_VERSION = "v6"


@dataclass(frozen=True)
class Prompt:
    version: str
    system: str
    user: str

    def messages(self, label: str) -> list[dict]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user.format(label=label.strip())},
        ]

    @property
    def fingerprint(self) -> str:
        """Changes when the prompt text or the reply schema changes, so caches re-ask."""
        blob = "\x00".join([self.system, self.user, json.dumps(REPLY_SCHEMA, sort_keys=True)])
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load(version: str = DEFAULT_VERSION) -> Prompt:
    folder = resources.files("georef.parsing").joinpath("prompts", version)
    system = folder.joinpath("system.md").read_text(encoding="utf-8").rstrip()
    user = folder.joinpath("user.md").read_text(encoding="utf-8").rstrip()
    if "{label}" not in user:
        raise ValueError(f"prompts/{version}/user.md has no {{label}} placeholder")
    # Fails now, naming the file, rather than at the first label.
    user.format(label="")
    return Prompt(version=version, system=system, user=user)


def versions() -> list[str]:
    root = resources.files("georef.parsing").joinpath("prompts")
    return sorted(p.name for p in root.iterdir() if p.is_dir())
