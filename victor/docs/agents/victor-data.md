# Victor-Data

**Owns:** `victor/data`

## Brief

Builds the training data pipeline: sources a subset of an open dataset
(FineWeb, SlimPajama, or C4 — picks one and justifies it), builds a
tokenization pipeline reusing an existing tokenizer, builds a streaming
loader supporting curriculum-style variable-length sequences. Reports
token counts and quality spot-checks. Does not download more than a few
GB without sign-off.

## Coordination

Coordinate via `victor/docs/PROJECT.md` and `victor/docs/CONVENTIONS.md`.
Do not modify another agent's directory. Report progress and open
questions back to the human lead before proceeding to any step that costs
money or downloads significant data.
