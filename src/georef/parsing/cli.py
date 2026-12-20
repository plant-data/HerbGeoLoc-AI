"""`uv run parse "<label>"`: parse one or more labels and print the result as JSON.

    uv run parse "Gola del Furlo, M. Pietralata*, 900 m."
    uv run parse --file labels.txt
    uv run parse --show-prompt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from georef.parsing import Parser
from georef.parsing import client as _client
from georef.parsing import prompt as _prompt

DEFAULT_CACHE = Path(".cache/parse.jsonl")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("labels", nargs="*", help="label texts")
    ap.add_argument("--file", type=Path, help="one label per line")
    ap.add_argument("--model", choices=sorted(_client.ENDPOINTS), default=None,
                    help="endpoint preset (default: $GEOREF_MODEL or gemma4)")
    ap.add_argument("--prompt", default=_prompt.DEFAULT_VERSION, choices=_prompt.versions())
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                    help="raw-reply cache (JSONL); --no-cache to always ask")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--show-prompt", action="store_true", help="print the messages and exit")
    args = ap.parse_args(argv)

    labels = list(args.labels)
    if args.file:
        labels += [ln for ln in args.file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.show_prompt:
        prompt = _prompt.load(args.prompt)
        for m in prompt.messages(labels[0] if labels else "<label>"):
            print(f"--- {m['role']}\n{m['content']}")
        print(f"--- fingerprint {prompt.fingerprint}")
        return 0
    if not labels:
        ap.error("give at least one label, or --file")

    parser = Parser(args.model, args.prompt, cache=None if args.no_cache else args.cache)
    if not _client.reachable(parser.endpoint):
        print(f"warning: {parser.endpoint.base_url} does not serve {parser.endpoint.model}; "
              "only cached labels will parse", file=sys.stderr)
    failed = 0
    for label in labels:
        result = parser.parse(label)
        failed += not result.ok
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
