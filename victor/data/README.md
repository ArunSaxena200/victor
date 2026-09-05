# Victor-Data (`mc_data`)

Training data pipeline for the Victor Memory Caching (MC) project:
dataset sourcing, tokenization (reusing an off-the-shelf tokenizer), and a
curriculum-style variable-length streaming loader for Victor-Model's
training code. See `victor/docs/PROJECT.md` / `CONVENTIONS.md` for the
project roadmap and cross-agent conventions this package follows.

## Dataset choice: FineWeb

Three candidates were compared (licensing, quality, HF availability, ease
of small-subset streaming) as instructed by the brief:

| | FineWeb | SlimPajama | C4 |
|---|---|---|---|
| License | ODC-BY 1.0, single-provenance CommonCrawl | Mixed: inherits RedPajama's per-source licenses, **including Books3** | ODC-BY 1.0, single-provenance CommonCrawl |
| Legal risk | Low | **Active litigation** (Dec 2025 proposed class action against Adobe over SlimLM, alleging Books3-derived-via-RedPajama-via-SlimPajama training; Books3/RedPajama also named in Apple, Salesforce suits) | Low |
| Documented quality | Ablated pipeline (arXiv:2406.17557); after HF's filter refinements, outperforms C4 and RedPajama-derived corpora in their 1.8B/27B-350BT-token ablations | N/A (RedPajama+extra dedup, not independently ablated against FineWeb) | Baseline; FineWeb's own ablations show it beaten once FineWeb's filters are added |
| HF availability | First-class `HuggingFaceFW/fineweb`, actively maintained, purpose-built small `sample-10BT/100BT/350BT` configs for exactly this kind of prototyping | `cerebras/SlimPajama-627B`, available but no small curated sample configs | `allenai/c4`, well-established, flat `.json.gz` shards |
| Small-subset streaming | Shards are ~2GB parquet -- see "Implementation notes" below for how we made this practical without downloading a full shard | Similar shard sizes to FineWeb, same litigation concern rules it out regardless | Shards are ~320MB `.json.gz`; straightforward but no purpose-built "sample" subsets and shards are still an order of magnitude more data than we need for a demo |

**Decision: FineWeb.** SlimPajama is ruled out primarily on legal-risk
grounds (Books3 provenance, active litigation as of Dec 2025) rather than
technical merit. Between FineWeb and C4, FineWeb has the stronger
documented-quality case and is the dataset HF itself positions as the
modern default for this exact use case (it explicitly ships `sample-10BT`
etc. for prototyping). C4's only edge was that its flat `.json.gz` shards
are trivially streamable; we closed that gap ourselves (see below), so it
no longer favors C4.

### Implementation notes: streaming FineWeb without downloading a shard

FineWeb's `sample-10BT` shards are ~2.1GB parquet files. Two approaches
were tried:

1. **`datasets` library streaming** (`load_dataset(..., streaming=True)`).
   In this environment this stalled for 3+ minutes with no row yielded and
   no bytes visible in the local HF cache before being killed -- likely
   related to this dataset's Xet storage backend / the sandboxed network
   path, not a fundamental limitation of the approach. Not pursued further
   given time constraints; worth retrying in Victor-Model's eventual
   training environment if a `datasets`-based loader is ever preferred.
2. **Custom HTTP Range reader** (what `mc_data.source` actually uses).
   Parquet files store row-group data first and a footer (with per-row-group
   byte offsets) at the end. `RangeHTTPFile` (a small `io.RawIOBase`
   subclass backed by `requests` + HTTP `Range` headers) lets
   `pyarrow.parquet.ParquetFile` read only the footer plus the specific row
   groups it's asked for -- pyarrow itself decides what byte ranges to
   request via `seek`/`read`, we just serve them without ever fetching the
   whole file. Measured cost: **~1.9MB compressed per row group of ~1000
   documents**, plus a one-time ~4-5MB footer fetch per shard opened
   (FineWeb's footer is unusually large because it lists per-column stats
   for all ~1049 row groups in the shard). This is what let us build a
   ~40k-document sample for ~89MB of actual network transfer against
   shards that are 2.1GB each (about 2% of one shard, per shard opened).

This also means: **the full FineWeb download this pipeline is designed
for does not require pulling multi-GB shards wholesale** -- scaling up
Phase 1's data volume can still use this same row-group-bounded reader,
just with a larger `max_row_groups_per_shard` / more `shard_indices`, and
the byte cost scales linearly and predictably with row groups requested.

## What was built

```
victor/data/
  pyproject.toml          installable package `mc_data` (mirrors victor/model's pattern)
  mc_data/
    config.py              dataclass + YAML config (FineWebSourceConfig, DownloadConfig,
                            TokenizerConfig, TokenizeConfig, CurriculumStage/Config,
                            DataPipelineConfig) -- same dataclass+YAML pattern victor/eval
                            already established, since no shared victor.config exists yet
    source.py               RangeHTTPFile + iter_fineweb_documents(_with_stats):
                            bounded, row-group-level streaming reader (see above)
    tokenizer.py            thin wrapper around tiktoken's GPT-2 BPE encoding (off-the-shelf,
                            not trained here); vocab_size=50257, eot_token=50256
    build_sample.py         orchestrates fetch -> clean/dedup -> tokenize -> write;
                            enforces a local hard-cap-bytes guard rail (default 1.5GB)
                            independent of the project-level spend rule
    dataset.py               CurriculumTokenDataset (torch IterableDataset) + curriculum_collate_fn:
                            the interface Victor-Model's training loop consumes
    spot_check.py            encoding/duplication checks, tokenizer round-trip checks,
                            per-curriculum-stage decoded excerpts
  scripts/
    build_sample.py          CLI for the above (what produced samples/ below)
    spot_check.py            CLI that writes samples/spot_check_report.md
  tests/                    15 unit tests, no network calls (source.py tested against
                            a fake in-memory HTTP session; run: `pytest tests/`)
  samples/                  the actual small sample built and checked in this session
    config.yaml             exact config used (tracked in git)
    tokens/fineweb_sample_stats.json   token counts etc. (tracked in git)
    spot_check_report.md    quality spot-check output (tracked in git)
    raw/fineweb_sample.jsonl            NOT tracked (127MB) -- regenerate via scripts/build_sample.py
    tokens/fineweb_sample.bin           NOT tracked (54MB) -- regenerate via scripts/build_sample.py
    tokens/fineweb_sample_doc_offsets.npy   NOT tracked -- regenerate via scripts/build_sample.py
```

### Cross-agent interface (for Victor-Model)

```python
from mc_data import (
    load_config, load_tokenizer, load_token_shard,
    CurriculumTokenDataset, curriculum_collate_fn,
)

config = load_config("victor/data/samples/config.yaml")
tokenizer = load_tokenizer(config.tokenizer)          # vocab_size == 50257
tokens = load_token_shard("victor/data/samples/tokens/fineweb_sample.bin")
ds = CurriculumTokenDataset(tokens, config.curriculum, seed=0)
loader = torch.utils.data.DataLoader(ds, batch_size=32, collate_fn=curriculum_collate_fn)

for batch in loader:
    logits = model(batch["input_ids"])                # (batch, seq_len, vocab_size)
    loss = F.cross_entropy(
        logits.transpose(1, 2), batch["labels"], ignore_index=-100
    )
    ...
    ds.notify_samples_seen(batch["input_ids"].shape[0])  # advances the curriculum
```

**Open item for Victor-Model:** `ModelConfig.vocab_size` currently
defaults to 256 (presumably a byte-level default from Phase 0 synthetic
tasks). For Phase 1 real-text pretraining it must be set to
`tokenizer.vocab_size` (50257) to match this pipeline's token ids.

**Multi-worker `DataLoader` caveat:** `CurriculumTokenDataset` is a plain
`IterableDataset`; with `num_workers > 0`, curriculum-stage-advance calls
from the main process do not reach already-spawned worker processes
(standard PyTorch multiprocessing semantics). Documented in the class
docstring. Fine for `num_workers=0`; if multi-worker throughput turns out
to matter, this needs a `multiprocessing.Value`-backed stage index instead
-- flagging now rather than silently shipping a loader that ignores
curriculum advances under multiprocessing.

## The sample actually built (this session)

- **Source:** `HuggingFaceFW/fineweb`, config `sample-10BT`, shards `000_00000.parquet`
  and `001_00000.parquet`, first 20 row groups of each (40 row groups total
  out of ~1049 per shard).
- **Network transfer:** **89.2 MB** total (44 HTTP range requests) --
  against two shards that are 2.1GB each, i.e. roughly 2% of either shard's
  bytes. Well inside the "tens to low hundreds of MB" target and far under
  the project's few-GB session cap.
- **Documents:** 39,985 seen -> 39,977 kept (6 dropped as too short to be
  useful at any curriculum stage, i.e. < 200 chars; 2 dropped as exact
  duplicates via SHA-256 of the cleaned text).
- **Tokens:** **27,998,874** (GPT-2 BPE), avg 700.4 tokens/doc, avg 4.41
  chars/token (in line with typical English-web BPE ratios).
- **Elapsed:** ~40 seconds end-to-end (fetch + clean + tokenize + write).
- Full numbers: `samples/tokens/fineweb_sample_stats.json` (tracked in git).

## Quality spot-checks (see `samples/spot_check_report.md`, tracked in git)

- **Encoding:** 25/25 sampled documents are valid UTF-8; 0/25 contain a
  Unicode replacement character (U+FFFD). (Some sampled excerpts render
  odd-looking glyphs in a plain-ASCII terminal -- verified these are
  ordinary characters like U+2019 RIGHT SINGLE QUOTATION MARK, i.e. a
  terminal-font display artifact, not a data problem; checked by codepoint,
  not by eye.)
- **Boilerplate/duplication:** average within-document duplicate
  non-blank-line ratio 0.003 across the 25 sampled docs -- i.e. FineWeb's
  own dedup/filtering is doing its job; we saw no nav-menu-repetition-style
  documents in the sample.
- **Tokenizer round-trip:** 10/10 sampled documents encode-then-decode back
  to byte-identical text.
- **Curriculum excerpts:** one random window decoded per stage (short
  64-128, medium 128-384, long 384-1024 tokens) directly from the tokenized
  shard -- all three read as coherent (if mid-sentence-truncated, as
  expected from windowing) English prose; the "short" stage excerpt visibly
  crosses a document boundary at `<|endoftext|>`, confirming the separator
  is present and decodes correctly.

## Reproducing / extending

```bash
cd victor/data
pip install -e .
python scripts/build_sample.py --max-row-groups-per-shard 20 --max-docs-total 40000 --shards 0 1
python scripts/spot_check.py
pytest tests/
```

## Scaling to full Phase 1 volume -- needs project-lead sign-off

This session's sample (28M tokens, 89MB fetched) is a working-pipeline
demo, not Phase 1 training data. `PROJECT.md`'s Phase 1 target is a
~125M-parameter model; a commonly used rule of thumb (Chinchilla-style,
~20 tokens/parameter) would put a *compute-optimal* pretrain run around
**~2.5B tokens**, and real small-model pretraining recipes often go
further (SmolLM-135M/360M were trained on hundreds of billions of tokens
from a FineWeb-Edu mixture). Even a deliberately modest Phase 1 corpus
(say, low hundreds of millions to a few billion tokens) is **1-2 orders of
magnitude more than this session's sample and would require downloading
well above the "few GB" session cap** -- e.g. ~2.5B GPT-2 tokens at this
sample's ~4.4 chars/token and FineWeb's ~1.9MB-compressed-per-1000-docs
ratio implies roughly 5-10GB+ of actual HTTP transfer, scaling with however
many row groups are requested.

**This has not been done.** Before any of the following happens, it needs
explicit project-lead sign-off per `PROJECT.md`'s spend rule:

1. Deciding the actual Phase 1 token budget (depends on Victor-Model's
   final parameter count and training-compute budget, not yet finalized
   as of this writing).
2. Raising `DownloadConfig.max_row_groups_per_shard` /
   `shard_indices` (and `build_sample.run`'s `hard_cap_bytes` guard, which
   currently raises `EstimatedTooLargeError` above 1.5GB estimated fetch)
   to whatever that budget requires.
3. Running the actual multi-GB fetch (this pipeline's fetch cost scales
   linearly and predictably with row groups requested, so the exact byte
   cost can be quoted in advance once the token target is set).

Everything else in this package (tokenizer, curriculum dataset, collate
function, config format) is already sized to handle a much larger token
shard without changes -- `load_token_shard` memory-maps the `.bin` file
rather than loading it into RAM, so scaling up the sample does not require
touching `dataset.py`.
