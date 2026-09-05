# Victor-Eval

Benchmark harness for the Memory Caching (MC) project. Owned by
Victor-Eval; see `victor/docs/PROJECT.md` and `victor/docs/CONVENTIONS.md`
for the overall roadmap and shared conventions this package follows.

**Reporting policy**: everything in this package reports numbers only.
Nothing here ranks, sorts by "best," or annotates a winner between MC and
a baseline -- see `results.format_comparison_table`. Interpretation of
results is left to whoever reviews a phase gate.

## Status: harness verified against toy models, no real checkpoints yet

Victor-Model's `mc_model` package exists but is mid-revision (adding a
second `LinearAttentionBackbone`) and no trained checkpoints exist yet.
Every benchmark in this package is therefore verified against small,
randomly-initialized toy models in `dummy_model.py` (untrained, and not
implementations of the paper's actual MC mechanism -- they exist only to
exercise the harness's plumbing). Swap in real Victor-Model checkpoints
via `model_interface.load_checkpoint` once it's implemented -- see that
module's docstring for the confirmed planned integration path
(Victor-Infra's `CheckpointManager` + Victor-Model's `ModelConfig`/
`build_mc_model`/`build_baseline_model`), left as a stub for now by
design (see "Open questions" below).

## Layout

```
victor/eval/
  config.py            Shared dataclass config + YAML round-trip (EvalRunConfig, ModelSpec)
  model_interface.py    SequenceModel protocol + CheckpointSpec + load_checkpoint (stub)
  dummy_model.py         Toy random-init models used for harness verification
  results.py             ResultRecord + comparison-table formatting (the reusable bit)
  logging_utils.py       runs/{name}/{config.yaml,metrics.jsonl,summary.md} per CONVENTIONS.md
  tasks/
    needle_haystack.py    Synthetic long-range recall (needle-in-haystack)
    ruler_subset.py        Reduced, synthetic RULER-style long-context subset
    ruler_qa.py             Real-corpus RULER-style QA (SQuAD/HotpotQA-based)
    ruler_qa/data/           Extracted local JSONL subsets (see that dir's README.md)
  lm_harness/
    model_wrapper.py        SequenceModel -> lm-eval `LM` adapter + perplexity helper
    tokenizer.py             Minimal whitespace tokenizer (toy, until Victor-Data's is available)
    runner.py                 Wires the wrapper + local custom task into one call
    tasks/synthetic_recall/    Local, no-download custom lm-eval task (fictional data)
  scripts/                 CLI entry points (see below)
  tests/                    pytest suite (`pytest victor/eval/tests`)
  runs/                     Local smoke-test run outputs (see "Where runs are written")
```

## Running the smoke tests

From the repo root, with the repo root on `PYTHONPATH` (or via `python -m`,
which adds the current directory automatically):

```
python -m victor.eval.scripts.run_needle_haystack
python -m victor.eval.scripts.run_ruler_subset
python -m victor.eval.scripts.run_ruler_qa           # real-corpus QA, needs tiktoken (core dep)
python -m victor.eval.scripts.run_lm_harness_smoke   # requires lm-eval, see below
python -m victor.eval.scripts.run_all_smoke          # everything in one comparison table
```

Each writes a run folder under `victor/eval/runs/` with `config.yaml`,
`metrics.jsonl`, and `summary.md`, and prints the comparison table to
stdout. All five accept `--seq-lengths`, `--n-samples`, `--seed`, etc. --
run with `--help` for the full list.

Unit/integration tests: `python -m pytest victor/eval/tests` (42 tests run
with just the core dependencies installed [torch/pyyaml/tiktoken]; 3 more
lm-eval integration tests run and pass once `lm-eval` is also installed --
see below -- for 45 total).

## What's implemented

- **Needle-in-haystack** (`tasks/needle_haystack.py`): a `[NEEDLE_MARKER,
  value]` pair is planted at a random position in a sequence of random
  distractor tokens; a `QUERY_MARKER` is appended; the model is scored on
  whether its next-token prediction at the query position matches the
  planted value. Token-id level (no real tokenizer needed), so it runs
  against any `SequenceModel` regardless of Victor-Data's eventual
  tokenizer. Metric: `recall_accuracy`.

- **RULER-style subset** (`tasks/ruler_subset.py`) -- six synthetic,
  no-download task categories representative of RULER's task families:
  `niah_single`, `niah_multikey`, `niah_multivalue`, `niah_multiquery`,
  `variable_tracking` (multi-hop variable chain resolution),
  `frequent_token`. Metric: `recall_accuracy` per subtask. The multivalue/
  multiquery variants are **reduced** relative to real RULER (they check
  the single most-recent value / the single final query, not the full
  set/list RULER's own scoring expects -- see the module docstring for
  exactly what's simplified and why). **Still not implemented**: real
  word-frequency CWE/FWE (would need a real text corpus) and RULER's
  official effective-context-length aggregation methodology across all 13
  of its tasks.

- **RULER-style real-corpus QA** (`tasks/ruler_qa.py`) -- RULER's own
  `qa_1`/`qa_2` long-document QA tasks, built on real SQuAD and HotpotQA
  data (project-lead-authorized download, capped at 1GB; see
  `tasks/ruler_qa/README.md` for the exact bytes transferred and what was
  fetched). `qa_1_squad`: a SQuAD question's gold passage planted among
  distractor passages padded to a target context length. `qa_2_hotpotqa`:
  a HotpotQA multi-hop question with its own ~10-paragraph distractor
  context. Both use real greedy generation (not single-token argmax) and
  SQuAD-style normalized substring/exact-match scoring, reported as
  `accuracy`. Uses real GPT-2 BPE tokens (via `tiktoken`, same encoding
  Victor-Data chose) rather than the synthetic vocabularies used
  elsewhere in this package. **Not implemented**: RULER's token-F1
  metric (exact/substring match only, to stay within the currently
  three approved metric names -- see "Open questions").

- **lm-evaluation-harness integration** (`lm_harness/`): `SequenceModelLM`
  adapts any `SequenceModel` to lm-eval's `LM` abstract class
  (`loglikelihood`, `loglikelihood_rolling`, `generate_until`), verified
  end-to-end against a local, no-download custom task
  (`lm_harness/tasks/synthetic_recall/`, entirely fictional data --
  made-up "vault access codes," not real-world facts) run through the
  real `lm_eval` package. Also includes `compute_perplexity`, a direct
  helper independent of lm-eval's own perplexity metric naming, so a
  `perplexity` ResultRecord can be logged the same way regardless of which
  task produced it.

- **Comparison table** (`results.py`): `ResultRecord` (model, architecture,
  task, seq_len, metric_name, metric_value, n_samples, extra) +
  `format_comparison_table` (Markdown) / `format_comparison_table_csv`
  (CSV) / `records_to_jsonl` / `records_from_jsonl`. Generic by
  construction -- every task runner above and any future Phase 1/2
  experiment funnels through this same format.

## Real-corpus data (ruler_qa) and download accounting

`tasks/ruler_qa.py` is the one part of this package that uses real
downloaded text (everything else is purely synthetic). This required
project-lead sign-off per PROJECT.md/CONVENTIONS.md's spend rule --
**granted 2026-09-05, capped at 1GB combined download**. Actual network
transfer: **375,534,656 bytes** (~358 MiB) total, for the **validation
splits only** of `rajpurkar/squad` (16,285,863 bytes) and
`hotpotqa/hotpot_qa` `distractor` config (359,248,793 bytes) -- well
under the cap. Full breakdown, including why the "validation split only"
request still pulled down each dataset's complete source files (a
legacy-script-loader quirk, not a scope overrun), is in
`tasks/ruler_qa/README.md`.

Only a small extracted, self-contained JSONL subset (~1.5MB, 300 SQuAD +
200 HotpotQA examples) was committed to the repo
(`tasks/ruler_qa/data/*.jsonl`); the raw ~1GB local HF cache used to
extract it was deleted afterward and was never part of this repo.
`tasks/ruler_qa.py` itself depends only on those local JSONL files plus
`tiktoken` -- no network access or `datasets` package needed to run the
benchmark, only to regenerate the extract (see that README for how).

## lm-evaluation-harness setup

`lm-eval` (EleutherAI's `lm-evaluation-harness`) is an optional dependency
(see `requirements.txt`). On this development machine (Windows), a normal
`pip install lm-eval` into the default environment failed with:

```
ERROR: Could not install packages due to an OSError: [Errno 2] No such
file or directory: '...\\lm_eval\\tasks\\arabic_leaderboard_complete\\
arabic_leaderboard_alghafa\\arabic_leaderboard_alghafa_multiple_choice_
facts_truefalse_balanced_task.yaml'
HINT: This error might have occurred since this system does not have
Windows Long Path support enabled.
```

This is a Windows `MAX_PATH` (260 char) limitation, not a defect in this
integration code -- lm-eval bundles hundreds of task YAMLs and some
resulting paths exceed 260 characters when combined with a typical
site-packages path. Two workarounds (either works; this project used the
first for verification and did not change any system/registry setting):

1. **Install into a venv rooted at a short path**, e.g.:
   ```
   python -m venv C:\ev\.venv
   C:\ev\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
   C:\ev\.venv\Scripts\pip install lm-eval
   ```
   Then run this package's scripts/tests with that interpreter and the
   repo root on `PYTHONPATH`.
2. **Enable Windows long-path support** (`LongPathsEnabled` registry key /
   Group Policy) -- a machine-level change, so left to the project lead
   rather than done here.

Separately: always construct lm-eval's `TaskManager` with
`include_defaults=False` when only running a local custom task (as
`lm_harness/runner.py` does) -- with the default `include_defaults=True`,
`TaskManager()` scans/imports lm-eval's entire bundled task library, which
was observed to hang indefinitely in this environment even with
`HF_HUB_OFFLINE=1` set. `include_defaults=False` skips that scan entirely
and is all that's needed since `synthetic_recall` is registered via
`include_path`.

## Comparison table format

```python
from victor.eval.results import ResultRecord, format_comparison_table

records = [
    ResultRecord(model="dummy_rnn", architecture="dummy_baseline_rnn",
                 task="needle_haystack", seq_len=128,
                 metric_name="recall_accuracy", metric_value=0.42, n_samples=64),
    # ... more records, from any task/runner ...
]
print(format_comparison_table(records))
```

Produces a Markdown table with columns `model | architecture | task |
sequence length | metric | value | n_samples`. `format_comparison_table_csv`
gives the same data as CSV. Rows are emitted in input order -- callers
control any sort order; the formatter never ranks or labels a winner.

## Where runs are written

`victor/docs/CONVENTIONS.md` specifies a top-level `runs/` directory
"created by whichever agent runs the first experiment." Victor-Eval's
operating brief restricts it to only creating/editing files inside
`victor/eval`, so `logging_utils.create_run_dir` defaults to
`victor/eval/runs/` for this package's own smoke-test output. `runs_root`
is a parameter specifically so that whoever runs real Phase 1/2
experiments can point it at the project's shared top-level `runs/`
directory instead (no code change needed).

## Resolved (previously open) questions

1. ~~**New metric names**~~ -- **Resolved 2026-09-05**: `perplexity` and
   `accuracy` are now confirmed in `CONVENTIONS.md` alongside
   `recall_accuracy`. Use exactly these three names going forward; any
   further new metric name (e.g. a future token-F1 metric for ruler_qa)
   should be proposed to the project lead first.
2. ~~**RULER real-corpus QA coverage**~~ -- **Resolved 2026-09-05**:
   downloading small subsets of SQuAD + HotpotQA (capped at 1GB) was
   authorized; implemented in `tasks/ruler_qa.py`. See "Real-corpus data"
   above for the exact download accounting.
3. ~~**Checkpoint format**~~ -- **Resolved (as a plan) 2026-09-05**: the
   target integration is Victor-Infra's `CheckpointManager` +
   Victor-Model's `ModelConfig`/`build_mc_model`/`build_baseline_model`
   (documented in full in `model_interface.py`'s docstring). Not yet
   implemented on purpose -- Victor-Model's `mc_model` package is
   mid-revision and no trained checkpoints exist yet, so
   `model_interface.load_checkpoint` stays a `NotImplementedError` stub
   until that settles (per explicit lead instruction not to build ahead
   of it). One sub-question remains open: where `ModelConfig` itself gets
   serialized alongside a `CheckpointManager` payload hasn't been decided
   between Victor-Model and Victor-Infra yet.

## Still-open questions for the project lead / other agents

1. **Config mechanism**: `CONVENTIONS.md` doesn't yet specify a config
   mechanism beyond "reuse whatever Victor-Model/Victor-Infra pick." Absent
   one so far, `config.py` defines its own small dataclass+YAML pattern for
   eval's own run configs; happy to switch to a shared module once one
   exists.
2. **lm-eval install**: works via a short-path venv workaround (documented
   above); enabling Windows long-path support machine-wide would be
   cleaner but is a system-level change left for the lead to decide on.
3. **RULER F1 metric**: real RULER scores QA (and would score
   multivalue/multiquery, if done in full) with token-level F1, not just
   exact/substring match. Not implemented here to stay within the three
   currently-approved metric names -- worth a name proposal to the lead if
   finer-grained QA scoring becomes useful later.
