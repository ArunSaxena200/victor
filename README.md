# Memory Caching (MC) Research Project

Implementation of ideas from Google's "Memory Caching: RNNs with Growing
Memory" (arXiv 2602.24281) — giving RNNs a growing, checkpointed memory
instead of a single fixed hidden state, to reduce reliance on
Transformer-style KV caching.

Start here: [`project/docs/PROJECT.md`](./project/docs/PROJECT.md) for
goals and the phased roadmap, and
[`project/docs/CONVENTIONS.md`](./project/docs/CONVENTIONS.md) for shared
style/logging conventions all agents follow.

## Layout

- [`project/model/`](./project/model/) — model architecture and training
  code. Owned by **Victor-Model**.
- [`project/data/`](./project/data/) — data loading, tokenization,
  dataset prep. Owned by **Victor-Data**.
- [`project/eval/`](./project/eval/) — evaluation harnesses, benchmarks,
  metrics. Owned by **Victor-Eval**.
- [`project/infra/`](./project/infra/) — environment, deploy, compute
  configs. Owned by **Victor-Infra**.
- [`project/docs/`](./project/docs/) — project docs and conventions.
  Owned by **Victor-Lead** (project setup/coordination).
