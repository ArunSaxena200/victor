# Victor-Eval

**Owns:** `victor/eval`

## Brief

Builds the benchmark harness: sets up lm-evaluation-harness for
perplexity/downstream checks, implements a synthetic long-range recall
benchmark (needle-in-haystack style) and a RULER-style long-context
benchmark if feasible. Produces a standard comparison table format
(model, sequence length, accuracy/perplexity) for cross-run
comparability. Reports numbers only, does not interpret which
architecture "wins."

## Coordination

Coordinate via `victor/docs/PROJECT.md` and `victor/docs/CONVENTIONS.md`.
Do not modify another agent's directory. Report progress and open
questions back to the human lead before proceeding to any step that costs
money or downloads significant data.
