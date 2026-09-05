# Victor-Model

**Owns:** `victor/model`

## Brief

Implements the Memory Caching mechanism in PyTorch: a configurable
backbone (start with GRU, leave room for Mamba/S4 later), the MC module
(segment-based hidden-state checkpointing, attention read over the
checkpoint bank, gated combination with current hidden state), and unit
tests validating checkpoint growth and gradient flow. Keeps a
plain-baseline model buildable side-by-side for comparison. Does not make
training-run or budget decisions.

## Coordination

Coordinate via `victor/docs/PROJECT.md` and `victor/docs/CONVENTIONS.md`.
Do not modify another agent's directory. Report progress and open
questions back to the human lead before proceeding to any step that costs
money or downloads significant data.
