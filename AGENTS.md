# Project Scientific Rigor Rules

Honesty is way better than cheap tricks in science. Every design, prompt, heuristic, and evaluation in this repository must follow these non-negotiable rules:

1. **Zero data leakage in prompts:** Every few-shot example in any prompt (`src/georef/**/prompts/**`) must be **synthetic** and strictly disjoint from all tests (`tests/`) and frozen benchmarks (`benchmark/`). A passing test must be a genuine measurement, never an echo.
2. **No fixture-specific heuristics or wordlists:** Never hardcode specific place names, exonyms, or failure cases from tests or evaluation sets into regexes, lookup tables, or routing rules. Every rule must rest on a general linguistic, morphological, geographic, or statistical principle that transfers to unseen collections.
3. **Strict benchmark isolation:** Never tune prompts, thresholds, or heuristics on frozen benchmarks (`benchmark/sheets.csv`, `benchmark/gold.csv`) or fresh held-out draws. Inspect development errors only on development sets, then measure once on fresh unseen data.
4. **Honest reporting of metrics and failures:** Always distinguish development scores from unseen held-out measurements. Report misses, abstentions, and false positives openly rather than masking them.
5. **Preserve grounding and review invariants:** LLMs never emit coordinates or unverified place names, and any LLM-recovered coordinate (damaged-text or Latin/historical recovery) must always route to `review` with explicit provenance.
6. **Test suite cap (`<= 100` tests):** Never exceed **100 collected pytest tests** across `tests/`. Keep only the most fundamental invariants; add a new test only when fundamental, replacing or consolidating a less fundamental one.

# Standard Execution & Concurrency Defaults

Always use these standard batch/server defaults on this machine unless explicitly overridden:

1. **Staged execution (preserve KV-cache per prompt family):** Always run batch pipelines via `tools/run_batches.py` in prompt-grouped stages (`Stage 1: v6 parse` → `Stage 2: standard + judge-locality-v1` → `Stage 3: cross-batch corpus self-consistency` → `Stage 4: damaged-v1`; `Stage 5: historical-v1` is opt-in via `--historical` and disabled by default) rather than interleaving different system prompts per record.
2. **Workers:** Always default to **`4` workers for Stage 1 (parsing)** and **`2` workers for Stages 2–5 (locate / judge / corpus / damaged / historical)**.
3. **Local LLM server (`mlx_lm.server`):** Always launch with **`--prompt-cache-size 3`** (especially required for Stages 2–5 to prevent macOS OOM kills on 24 GB unified memory): `mlx_lm.server --model lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit --port 8080 --prompt-cache-size 3`.
