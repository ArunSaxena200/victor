# Memory Caching (MC) — Project Overview

## Source

Google, "Memory Caching: RNNs with Growing Memory" (arXiv 2602.24281).

## Goal

Validate whether Memory Caching — giving an RNN a growing, checkpointed
memory instead of a single fixed hidden state — improves long-range recall
over a baseline RNN, at small scale. This project currently covers only
**Phase 0 through Phase 2**. No production-scale SLM work happens until
Phase 2 results justify it.

## Phased Roadmap

- **Phase 0 — Toy validation (done).** Synthetic long-range recall tasks,
  small hand-built models, sanity-check that MC's growing/checkpointed
  memory mechanism behaves as described in the paper and beats a matched
  fixed-hidden-state RNN baseline on toy data.
- **Phase 1 — Tiny real pretrain (~125M params).** Train MC and a baseline
  RNN of matched size on a small real text corpus. Confirm the mechanism
  still works outside synthetic tasks and gather first real-data recall
  metrics.
- **Phase 2 — Scaled ablations (350M–1B params).** Proper ablation studies
  isolating which parts of MC drive any improvement (memory growth policy,
  checkpointing strategy, memory read/write mechanism, etc.), compared
  against baseline RNN and, where useful, Transformer KV-cache baselines.
- **Phase 3 — Kernel optimization.** Only if Phase 2 shows a clear,
  ablation-supported win. Focus shifts to efficient kernels/implementation
  for MC's memory operations.
- **Phase 4 — Scale up.** Only if Phase 3 succeeds. Move toward
  production-relevant model scale.

Each phase gates the next. Do not begin a phase's work until the previous
phase's results have been reviewed.

## Spend Rule

**No cloud compute spend and no dataset download above a few GB happens
without explicit sign-off from the project lead (the user).** This applies
to every phase currently in scope (0–2) and remains the default for future
phases unless explicitly revised. Agents should propose spend/download
plans and wait for approval rather than executing them.

## Agent Ownership

This project is split across four implementation agents, each owning one
subdirectory:

- **Victor-Model** → `/victor/model`
- **Victor-Data** → `/victor/data`
- **Victor-Eval** → `/victor/eval`
- **Victor-Infra** → `/victor/infra`

See [`CONVENTIONS.md`](./CONVENTIONS.md) for the shared standards these
agents must follow so their output is compatible, and
[`agents/`](./agents/) for each agent's full brief.
