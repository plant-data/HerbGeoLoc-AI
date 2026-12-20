"""The reply contract the model is asked for, and the validated result the parser returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

KINDS = ("near", "between", "offset", "along", "from_to", "above", "below", "foot", "within")
QUALIFIERS = ("single", "range", "approximate", "above", "below")
DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW", "")

#: How a place's lookup query relates to its span (`ground.classify_query`).
READINGS = ("as_written", "expanded", "corrected")
RISKS = ("low", "medium", "high")

_STRINGS = {"type": "array", "items": {"type": "string"}}
_NUMBER = {"type": ["number", "null"]}

#: Sent as `response_format`. Servers that do not enforce it (mlx_lm.server does not)
#: still get it; the validator, not the schema, is the guarantee.
REPLY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["heading", "places", "origins", "habitat", "elevations", "relations",
                 "unresolved"],
    "properties": {
        "heading": _STRINGS,
        "places": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["text", "query"],
            "properties": {"text": {"type": "string"}, "query": {"type": "string"}},
        }},
        "origins": _STRINGS,
        "habitat": _STRINGS,
        "elevations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["text", "min", "max", "unit", "qualifier"],
            "properties": {
                "text": {"type": "string"}, "min": _NUMBER, "max": _NUMBER,
                "unit": {"type": "string"},
                "qualifier": {"type": "string", "enum": list(QUALIFIERS)},
            },
        }},
        "relations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["text", "kind", "subject", "anchors", "distance", "unit", "direction"],
            "properties": {
                "text": {"type": "string"},
                "kind": {"type": "string", "enum": list(KINDS)},
                "subject": {"type": "string"},
                "anchors": _STRINGS,
                "distance": _NUMBER,
                "unit": {"type": "string"},
                "direction": {"type": "string", "enum": list(DIRECTIONS)},
            },
        }},
        "unresolved": _STRINGS,
    },
}


@dataclass
class Place:
    text: str            # the label's own characters
    query: str           # the form to look it up under
    reading: str         # as_written | expanded | corrected
    doubtful: bool       # a '*', '!' or '?' marks it


@dataclass
class Elevation:
    text: str
    min: float | None
    max: float | None
    unit: str            # as written; "" when the label writes none
    qualifier: str


@dataclass
class Relation:
    text: str
    kind: str
    subject: str         # "" when the construction locates the collecting point itself
    anchors: list[str]
    distance: float | None
    unit: str
    direction: str


@dataclass
class Parse:
    """One label, parsed. Every string but `Place.query` is the label's own characters."""

    label: str
    heading: list[str] = field(default_factory=list)
    places: list[Place] = field(default_factory=list)
    origins: list[str] = field(default_factory=list)
    habitat: list[str] = field(default_factory=list)
    elevations: list[Elevation] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    #: How likely the text is a wrong transcription (prompt v4 on): low / medium / high.
    transcription_risk: str | None = None
    #: What the validator refused or changed, one line each: never silent.
    dropped: list[str] = field(default_factory=list)
    model: str = ""
    prompt: str = ""
    seconds: float | None = None
    cached: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def place_texts(self) -> list[str]:
        return [p.text for p in self.places]

    def to_dict(self) -> dict:
        return asdict(self)
