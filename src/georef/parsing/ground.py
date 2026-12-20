"""Grounding: is a string the model returned really in the label, and what does it say?

Nothing here knows a language or a vocabulary. The checks are about characters only, so
they hold for any collection: a span must be a substring of the label (accents, case and
spacing forgiven, then mapped back to the label's own characters), a number must be
written in its span, and a lookup query may differ from its span only by written-out
abbreviations or a mend of a letter or two.
"""

from __future__ import annotations

import re
import unicodedata

#: Characters a transcriber uses as doubt marks or for an unreadable letter.
DOUBT_MARKS = "*!?"


def fold_char(ch: str) -> str:
    """One character, lower-cased with its accents removed; may become several or none."""
    if ch in "ßẞ":
        return "ss"
    if ch in "æÆ":
        return "ae"
    if ch in "œŒ":
        return "oe"
    decomposed = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def fold(text: str) -> str:
    """Lower case, no accents, every run of whitespace one space, ends stripped."""
    out = "".join(fold_char(c) for c in text)
    return re.sub(r"\s+", " ", out).strip()


def _folded_with_index(text: str) -> tuple[str, list[int]]:
    """The folded label and, for every folded character, the label index it came from.

    Whitespace runs collapse to one space and typographic quotes and dashes are folded to
    their plain form, so a model that writes "l'Hospice" for "l’Hospice" still grounds.
    """
    chars: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            if chars and chars[-1] == " ":
                continue
            chars.append(" ")
            index.append(i)
            continue
        ch = {"’": "'", "‘": "'", "`": "'", "–": "-", "—": "-", "“": '"', "”": '"'}.get(ch, ch)
        for f in fold_char(ch):
            chars.append(f)
            index.append(i)
    return "".join(chars), index


def _find_literal_or_folded(needle: str, label: str) -> tuple[int, int] | None:
    """Return `(start, end)` indices of `needle` inside `label`, exact first then folded."""
    pos = label.find(needle)
    if pos != -1:
        return pos, pos + len(needle)
    hay, idx = _folded_with_index(label)
    folded_needle, _ = _folded_with_index(needle)
    folded_needle = folded_needle.strip()
    if not folded_needle:
        return None
    # Prefer a match on word boundaries, so "Ora" grounds on the word, not inside "Torre".
    for pattern in (
        r"(?<!\w)" + re.escape(folded_needle) + r"(?!\w)",
        re.escape(folded_needle),
    ):
        m = re.search(pattern, hay)
        if m:
            start = idx[m.start()]
            end = idx[m.end() - 1] + 1
            return start, end
    # OCR often inserts or drops spaces around hyphens ("Böhmisch- Leipa" vs "Böhmisch-Leipa").
    if "-" in folded_needle:
        flex = r"\s*-\s*".join(re.escape(part) for part in re.split(r"\s*-\s*", folded_needle))
        m = re.search(r"(?<!\w)" + flex + r"(?!\w)", hay)
        if m:
            start = idx[m.start()]
            end = idx[m.end() - 1] + 1
            return start, end
    return None


def find_span(span: str, label: str) -> str | None:
    """The label's own substring that `span` denotes, or None when it is not in the label.

    Exact first; then forgiving case, accents, whitespace and typographic punctuation.
    When the model attaches a trailing `*` without intervening sentence punctuation (e.g.
    `"Pixinamanna*"` for `"Pixinamanna.*"` or `"Tonneri di Seni*"` for `"Tonneri di Seni.*"`),
    grounds onto the label's own span (extending through punctuation to `*` when adjacent).
    What is returned is always the label's own characters, never the model's.
    """
    if not isinstance(span, str):
        return None
    needle = span.strip()
    if not needle:
        return None
    hit = _find_literal_or_folded(needle, label)
    if hit is not None:
        return label[hit[0]:hit[1]]
    if needle.endswith("*"):
        base = needle.rstrip("*").strip()
        if base:
            hit = _find_literal_or_folded(base, label)
            if hit is not None:
                start, end = hit
                tail = re.match(r"[\s.,;:)?!]*\*", label[end:])
                if tail:
                    return label[start:end + tail.end()]
                return label[start:end]
    return None


def is_doubtful(span: str, label: str) -> bool:
    """True when the transcriber marked the span, or the word right after it, as doubtful."""
    if any(m in span for m in DOUBT_MARKS):
        return True
    at = label.find(span)
    if at == -1:
        return False
    following = label[at + len(span): at + len(span) + 1]
    return following == "*"


# --------------------------------------------------------------------------------------
# Queries: written-out abbreviations and small mends
# --------------------------------------------------------------------------------------

_TOKEN = re.compile(r"[^\W\d_]+\.?|\d+|[!?|]", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(fold(text.replace("*", "")))


def _abbreviation_pattern(token: str) -> str:
    """The regex a written-out form of an abbreviated token must match.

    The abbreviation's letters must appear in order, the first one first: "m." matches
    "monte", "torr." "torrente", "pso." "passo", "mte." (from "M.te") "monte".
    """
    letters = token.rstrip(".")
    return re.escape(letters[0]) + "".join(r"\w*" + re.escape(c) for c in letters[1:]) + r"\w*"


def _is_abbreviation(token: str) -> bool:
    """A token ending in a full stop ("m.", "torr.", "merid."), or a short one ("st", "mt")."""
    letters = token.rstrip(".")
    return bool(letters) and letters.isalpha() and (token.endswith(".") or len(letters) <= 3)


def expands(text: str, query: str) -> bool:
    """True when `query` is `text` with abbreviations written out and nothing else changed.

    An abbreviation is a token that ends with a full stop ("M.", "Torr.", "merid."), one
    glued to the next by it ("M.te", "S.ta"), or a word of up to three letters ("St-Martin",
    "Mt Kenya"). Every other word must stay as it is.
    """
    raw = fold(text.replace("*", ""))
    # "m.te" and "s.ta" are one abbreviated word: join the pieces into one token.
    raw = re.sub(r"(\w)\.(\w)", r"\1\2.", raw)
    parts = []
    for tok in _TOKEN.findall(raw):
        if _is_abbreviation(tok):
            parts.append(_abbreviation_pattern(tok))
        else:
            parts.append(re.escape(tok.rstrip(".")))
    if not parts:
        return False
    pattern = r"\W*".join(parts)
    target = " ".join(_tokens(query))
    target = target.replace(".", "")
    return re.fullmatch(r"\W*" + pattern + r"\W*", target) is not None


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, plain dynamic programming."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _letters(text: str) -> str:
    return "".join(c for c in fold(text) if c.isalnum())


def mend_budget(text: str, query: str) -> int:
    """How many letters a mend may change: two, or a quarter of the shorter name."""
    shorter = min(len(_letters(text)), len(_letters(query)))
    return max(2, shorter // 4)


def classify_query(text: str, query: str) -> str:
    """How `query` relates to its span: as_written, expanded, corrected or rejected.

    "corrected" is a mend within `mend_budget`, measured on letters only; it may also
    write out abbreviations, as long as the mend stays within the budget once they are.
    Anything further is "rejected": the model proposed another name, which the parser
    never accepts as a query.
    """
    if _letters(text.replace("*", "")) == _letters(query):
        return "as_written"
    if expands(text, query):
        return "expanded"
    distance = edit_distance(_letters(text.replace("*", "")), _letters(query))
    if distance <= mend_budget(text, query):
        return "corrected"
    # A mend inside a name that also has abbreviations written out: compare word by
    # word, letting each abbreviation stand for the query word it expands to.
    if _mend_with_expansions(text, query):
        return "corrected"
    return "rejected"


def _mend_with_expansions(text: str, query: str) -> bool:
    src = re.sub(r"(\w)\.(\w)", r"\1\2.", fold(text.replace("*", "")))
    src_tokens = [t for t in _TOKEN.findall(src)]
    dst_tokens = [t.rstrip(".") for t in _tokens(query)]
    if len(src_tokens) != len(dst_tokens):
        return False
    changed = 0
    for s, d in zip(src_tokens, dst_tokens, strict=True):
        if _is_abbreviation(s) and re.fullmatch(_abbreviation_pattern(s), d):
            continue
        changed += edit_distance(s.rstrip("."), d)
    return 0 < changed <= mend_budget(text, query)


# --------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"\d[\d.,' ]*\d|\d")
_ELIDED = re.compile(r"(?<!\d)(\d{1,2})\s*[-–—]\s*(\d{3,4})(?!\d)")


def numbers_in(span: str) -> set[float]:
    """Every number written in a span, thousands separators allowed ("2,400", "2.400")."""
    found: set[float] = set()
    for m in _NUMBER.finditer(span):
        raw = m.group(0).strip()
        digits = re.sub(r"[^\d]", "", raw)
        if digits:
            found.add(float(digits))
        # A decimal point or comma may also be a decimal mark: "1.5 km".
        for sep in ".,":
            if raw.count(sep) == 1 and re.fullmatch(r"\d+[.,]\d{1,2}", raw):
                try:
                    found.add(float(raw.replace(",", ".")))
                except ValueError:
                    pass
        for part in re.split(r"[^\d]+", raw):
            if part:
                found.add(float(part))
    for m in _ELIDED.finditer(span):
        low, high = m.group(1), m.group(2)
        # "7-800": the lower bound lost its hundreds; it is 700.
        restored = low + high[len(low):]
        found.add(float(restored))
    if "½" in span:
        found |= {n + 0.5 for n in list(found)}
    return found


def number_written(value: float | int | None, span: str) -> bool:
    """True when `value` is null or is a number written in `span`."""
    if value is None:
        return True
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return any(abs(value - n) < 1e-9 for n in numbers_in(span))
