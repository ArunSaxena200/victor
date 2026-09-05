# Shared Conventions

These conventions apply across all four subdirectories (`model/`, `data/`,
`eval/`, `infra/`) so that Victor-Model, Victor-Data, Victor-Eval, and
Victor-Infra produce compatible, interoperable output. Read this before
writing code in any subdirectory.

## Python Style

- Python 3.11+.
- Format with `black` (default line length), lint with `ruff`.
- Type hints required on all public function signatures.
- One module = one clear responsibility; avoid god-files.
- No bare `except:`; catch specific exceptions.
- Prefer `dataclasses` or `pydantic` models over loose dicts for
  structured config/results objects passed between subdirectories.

## Framework

- **PyTorch** is the required framework for all model, training, and eval
  code. Do not introduce a second deep learning framework (e.g. JAX,
  TensorFlow) without project-lead sign-off — the four agents' outputs
  must interoperate, and mixed frameworks break that.
- **Confirmed config mechanism: `dataclass`-backed config objects, loaded
  from/to YAML.** Victor-Model, Victor-Data, and Victor-Infra independently
  converged on this pattern; Victor-Eval should follow it too rather than
  inventing a fourth. Each subdirectory may define its own dataclasses for
  its own concerns, but the load/dump mechanism (plain YAML files read into
  typed dataclasses) should be consistent so configs are easy to read and
  diff across the whole project.

## Experiment Logging & Naming

- All experiment runs are logged under a top-level `runs/` directory
  (created by whichever agent runs the first experiment), one subfolder
  per run.
- Run naming: `{phase}_{model}_{params}_{yyyymmdd}_{short-desc}`
  e.g. `phase1_mc_125m_20260905_baseline-vs-mc`.
- Each run folder must contain at minimum:
  - `config.yaml` (or equivalent) — exact hyperparameters/config used.
  - `metrics.jsonl` — one JSON object per logged step/epoch.
  - `summary.md` — a short human-readable result summary written at the
    end of the run (what was tested, headline numbers, pass/fail vs. the
    phase's success criterion).
- Metric names must be consistent across `model/`, `data/`, and `eval/`
  outputs (e.g. always `recall_accuracy`, never a mix of `recall_acc` /
  `recall_accuracy` / `acc_recall` across agents). If a new metric is
  introduced, document it in this file.
- Confirmed infra/telemetry metric names (proposed by Victor-Infra):
  `tokens_per_sec`, `gpu_hours_rate_usd`, `estimated_cost_per_million_tokens_usd`.
  Use these exact names in any `metrics.jsonl` entries touching throughput
  or cost.
- Confirmed eval metric names (proposed by Victor-Eval): `perplexity`,
  `accuracy`, `recall_accuracy` (the last already established above for
  needle-in-haystack/recall-style tasks), and `f1` (SQuAD-style token
  overlap F1, for real-corpus QA tasks like `ruler_qa`).
- Phase gate results (the go/no-go decision at the end of each phase) get
  written to `victor/docs/PROJECT.md`'s roadmap section or a linked
  phase-report doc, not left only in a run folder.

## Cross-Agent Interfaces

- Victor-Data owns the data loading/tokenization interface that
  Victor-Model's training code consumes — that interface should be
  defined once in `data/` and imported, not duplicated in `model/`.
- Victor-Eval owns evaluation harnesses/metrics and should consume
  checkpoints produced by `model/` via a documented, stable path/format
  (not ad hoc pickle loading) — agree the checkpoint format before Phase 1
  training starts.
- Victor-Infra owns environment/deploy/compute concerns (Docker, cluster
  configs, launch scripts) consumed by the other three; changes to
  compute environment that affect reproducibility should be reflected
  here.

## Spend Rule (repeated from PROJECT.md)

No cloud compute spend and no dataset download above a few GB without
project-lead sign-off. This applies regardless of subdirectory.
