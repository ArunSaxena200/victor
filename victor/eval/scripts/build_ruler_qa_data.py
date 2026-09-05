"""One-time data-extraction script for the `ruler_qa` real-corpus QA task.

Downloads the **validation splits only** of SQuAD (`rajpurkar/squad`) and
HotpotQA (`hotpotqa/hotpot_qa`, `distractor` config) via the `datasets`
library, and extracts a small local, self-contained subset into
`victor/eval/tasks/ruler_qa/data/*.jsonl`. Those JSONL files are what
`tasks/ruler_qa.py` actually reads at benchmark time -- this script does
not need to be re-run unless the extracted subset needs to change, and
`tasks/ruler_qa.py` itself has no dependency on `datasets` or network
access.

Sign-off: authorized by the project lead, capped at 1GB combined download
(see chat log / victor/eval/tasks/ruler_qa/README.md). Actual measured
download: 375,534,656 bytes (see that README for the exact breakdown) --
well under the cap.

Requires: `pip install datasets` (not in requirements.txt's default set,
since it's only needed to regenerate the local JSONL files, not to run
the benchmark). On Windows, point HF_HOME at a short path (e.g. `C:\\ev\\
hf_cache`) if you hit a MAX_PATH error from the cache's lock-file paths --
same class of issue documented for lm-eval in README.md.

Usage:
    python -m victor.eval.scripts.build_ruler_qa_data
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "tasks" / "ruler_qa" / "data"

N_SQUAD_EXAMPLES = 300
N_HOTPOTQA_EXAMPLES = 200
SEED = 0


def main() -> None:
    from datasets import load_dataset

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # --- SQuAD (qa_1) ---------------------------------------------------
    squad = load_dataset("rajpurkar/squad", split="validation")
    seen_contexts: dict[str, bool] = {}
    squad_examples = []
    for row in squad:
        ctx = row["context"]
        if ctx not in seen_contexts:
            seen_contexts[ctx] = True
            squad_examples.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "context": ctx,
                    "answer": row["answers"]["text"][0],
                }
            )
    rng.shuffle(squad_examples)
    squad_examples = squad_examples[:N_SQUAD_EXAMPLES]
    squad_path = OUT_DIR / "squad_qa1.jsonl"
    with squad_path.open("w", encoding="utf-8") as f:
        for ex in squad_examples:
            f.write(json.dumps(ex) + "\n")
    print(
        f"wrote {len(squad_examples)} examples to {squad_path} ({squad_path.stat().st_size} bytes)"
    )

    # --- HotpotQA (qa_2) -------------------------------------------------
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    hotpot_examples = []
    for row in hotpot:
        ctx = row["context"]  # {"title": [...], "sentences": [[...], ...]}
        paragraphs = ["".join(s) for s in ctx["sentences"]]
        hotpot_examples.append(
            {
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "titles": ctx["title"],
                "paragraphs": paragraphs,
            }
        )
    rng.shuffle(hotpot_examples)
    hotpot_examples = hotpot_examples[:N_HOTPOTQA_EXAMPLES]
    hotpot_path = OUT_DIR / "hotpotqa_qa2.jsonl"
    with hotpot_path.open("w", encoding="utf-8") as f:
        for ex in hotpot_examples:
            f.write(json.dumps(ex) + "\n")
    print(
        f"wrote {len(hotpot_examples)} examples to {hotpot_path} ({hotpot_path.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
