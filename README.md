# Memory Caching (MC) Research Project

Implementation of ideas from Google's "Memory Caching: RNNs with Growing
Memory" (arXiv 2602.24281) — giving RNNs a growing, checkpointed memory
instead of a single fixed hidden state, to reduce reliance on
Transformer-style KV caching.

Start here: [`victor/docs/PROJECT.md`](./victor/docs/PROJECT.md) for
goals and the phased roadmap, and
[`victor/docs/CONVENTIONS.md`](./victor/docs/CONVENTIONS.md) for shared
style/logging conventions all agents follow.

## Layout

- [`victor/model/`](./victor/model/) — model architecture and training
  code. Owned by **Victor-Model**.
- [`victor/data/`](./victor/data/) — data loading, tokenization,
  dataset prep. Owned by **Victor-Data**.
- [`victor/eval/`](./victor/eval/) — evaluation harnesses, benchmarks,
  metrics. Owned by **Victor-Eval**.
- [`victor/infra/`](./victor/infra/) — environment, deploy, compute
  configs. Owned by **Victor-Infra**.
- [`victor/docs/`](./victor/docs/) — project docs and conventions.
  Owned by **Victor-Lead** (project setup/coordination).
