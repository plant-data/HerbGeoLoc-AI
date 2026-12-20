# TDWG Benchmark Dataset

- `benchmark/tdwg_300.csv` — 300 herbarium specimen labels sampled blindly by label structure (zero model-outcome filtering, zero quarantined geographic columns) across 14 collections, covering Italian & European localities, botanical Latin, multi-place spans, directional/distance offsets, repository-header traps, OCR damage, and cultivated/botanic-garden abstention cases.

Columns: `benchmark_id`, `category`, `collectionCode`, `occurrenceID`, `recordedBy`, `eventDate`, `scientificName`, `verbatimLocality`.

### Categories in `tdwg_300.csv`

| Category | Count |
|---|---:|
| `other_european` | 65 |
| `italian_alpine_elevation` | 50 |
| `italian_lowland_mediterranean` | 50 |
| `latin_language` | 35 |
| `between_two_places` | 30 |
| `offset_relational` | 30 |
| `repository_header_trap` | 15 |
| `asterisk_heavy` | 15 |
| `cultivated` | 10 |
| **Total** | **300** |

Run with the batch pipeline:

```bash
uv run python tools/run_batches.py --src benchmark/tdwg_300.csv --dir runs/tdwg_300 --focus world --split --batch 1 --merge --single-batch
```
