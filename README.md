# HerbGeoLoc-AI

Natural-history specimen label georeferencing pipeline (`parsing` → `candidates` → `locate`).

## Install & Setup

```bash
uv sync
uv run candidates-index --build          # Build data/geonames.duckdb
uv run italy-index --build               # Optional: Italy OSM/Overture/Wikidata layer
uv run python -m georef.candidates.extents --build  # Optional: global Overture extents
```

Environment variables (for any OpenAI-compatible LLM server, default `http://localhost:8080/v1`):
- `GEOREF_BASE_URL` — OpenAI-compatible base URL (e.g. `http://127.0.0.1:8000/v1`)
- `GEOREF_MODEL_ID` — model ID override
- `GEOREF_MODEL` — named endpoint preset (default `gemma4`)
- `GEOREF_FOCUS` — default geographic focus (`IT`, `IT,CH,AT`, or `world`)

> **Hardware note:** Default server, KV-cache, and worker configurations (`--workers 4`, `--locate-workers 2`, `mlx_lm.server --prompt-cache-size 3`, DuckDB memory caps) are optimized to run locally on a **MacBook Air M3 with 24 GB RAM**. On machines with more or less memory, adjust worker counts and server cache settings accordingly.

## Commands & Flags

### Index builders
- `uv run candidates-index [--build] [--check]`
- `uv run italy-index [--build] [--check] [--source PATH] [--db PATH]`
- `uv run python -m georef.candidates.extents [--build] [--check]`

### Single-label CLIs
- `uv run parse [LABELS ...] [--file PATH] [--model NAME] [--prompt VERSION] [--cache PATH] [--no-cache] [--show-prompt]`
- `uv run candidates [LABEL ...] [--places NAME ...] [--top N] [--model NAME]`
- `uv run locate LABEL ... [--model NAME] [--collection CODE] [--collector NAME] [--date DATE] [--no-judge] [--historical] [--json]`

### Batch pipeline (`tools/run_batches.py`)
```bash
uv run python tools/run_batches.py --src INPUT.csv --dir runs/out --split --batch 1 --merge
```
Flags:
- `--src PATH` — input CSV/TSV
- `--dir PATH` — run output directory
- `--locality-col COL` — locality column name (default `verbatimLocality`)
- `--collection CODE` — default collection code
- `--focus SPEC` — geographic focus: ISO-2 code(s) (`IT`, `IT,CH,AT`) or `world` (default `IT`)
- `--batch-size N` — unique labels per batch (default `3000`)
- `--limit N` — sample N rows before splitting
- `--seed N` — random seed for `--limit`
- `--exclude-benchmark` — exclude benchmark records
- `--split` — deduplicate input and write batch TSVs
- `--batch N [N ...]` — run Stages 1–2 on specified batch numbers
- `--stage2-only` — run Stages 1–2 without running Stages 3–5
- `--finalize` — run Stages 3–5 across all completed Stage 2 batch checkpoints
- `--single-batch` — run Stage 3–5 immediately on a single batch
- `--merge` — merge batch outputs back to full Darwin Core CSV + `_small.csv`
- `--prompt VERSION` — parser prompt version (default `v7`; `v6` also available)
- `--workers N` — Stage 1 parse workers (default `4`)
- `--locate-workers N` — Stages 2–5 workers (default `2`)
- `--no-judge` — disable LLM disambiguation judge
- `--historical` — enable opt-in Stage 5 Latin/historical recovery
- `--skip-existing` — skip already-finished batch outputs
- `--seed-stage2-dir PATH` — reuse existing Stage 2 checkpoints (repeatable)

### Other tools
- `uv run python tools/trace.py [LABEL ...] [--model NAME] [--prompt VERSION] [--collection CODE] [--collector NAME] [--date DATE] [--no-judge] [--no-open] [--out PATH] [--serve] [--port N]`
- `uv run python tools/strip_low_confidence.py INPUT [INPUT ...] [--out PATH] [--levels LEVEL ...]`
- `uv run python tools/benchmark.py {draw|run|score} ...`
  - `draw [--n N] [--seed N] [--out PATH] [--force]`
  - `run [--sheets PATH] [--gold PATH] [--model NAME] [--no-judge] [--limit N] [--out PATH]`
  - `score PREDICTIONS [--gold PATH] [--out PATH]`
- `uv run python tools/collection_prior.py`

## Benchmark Data

- [benchmark/tdwg_300.csv](benchmark/tdwg_300.csv) — 300-record TDWG benchmark (Italian, European, botanical Latin, relational/offset, repository-header trap, OCR-damaged, and cultivated labels).

## Tests & Lint

```bash
uv run pytest
uv run ruff check src/ tools/ tests/
```
