"""lm-evaluation-harness (EleutherAI `lm-eval`) integration for victor/eval.

`model_wrapper.py` adapts any `SequenceModel` (model_interface.py) -- a
dummy toy model today, a Victor-Model checkpoint later -- into the `LM`
interface lm-eval expects, so perplexity/downstream tasks can be run
against whatever checkpoint format Victor-Model eventually produces
without eval/ needing to know about lm-eval's internals more than once.

`tasks/synthetic_recall/` is a small custom lm-eval task defined entirely
from local files (a handful of JSONL examples + a task YAML) so the
integration can be exercised end-to-end without downloading any real
eval dataset.

Environment note: on this development machine, installing the real
`lm-eval` pip package into the default environment hit Windows's MAX_PATH
(260 char) limit because some of lm-eval's bundled task YAML paths are
very long (e.g. `lm_eval/tasks/arabic_leaderboard_complete/...`). See
victor/eval/README.md for the workaround (a venv at a short path, or
enabling Windows long-path support) -- this is an environment quirk, not
a defect in this integration code.
"""
