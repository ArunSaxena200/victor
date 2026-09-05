# ruler_qa data

Local, self-contained extracts used by `victor/eval/tasks/ruler_qa.py`'s
`qa_1_squad` and `qa_2_hotpotqa` real-corpus long-document QA tasks
(RULER's own `qa_1`/`qa_2` naming). Generated once by
`victor/eval/scripts/build_ruler_qa_data.py`; `tasks/ruler_qa.py` itself
only reads the JSONL files here and never re-downloads anything.

## Sign-off and download accounting

Authorized by the project lead on 2026-09-05, capped at 1GB combined
download, to fill in `ruler_subset.py`'s previously-flagged gap (real
long-document QA needs real text, unlike the rest of this package's
purely synthetic tasks).

**Only the `validation` split of each dataset was requested** (not full
train), per the authorization's "small subsets/splits (not full train if
avoidable)" instruction:
- `rajpurkar/squad`, split=`validation`
- `hotpotqa/hotpot_qa`, config=`distractor`, split=`validation`

**Exact network bytes downloaded** (measured as the Hugging Face Hub
cache's raw file size after the run, i.e. what was actually transferred
over the network -- not the larger locally-materialized Arrow cache,
which is disk-side deserialization overhead, not network traffic):

| dataset | hub cache raw bytes |
| --- | --- |
| `rajpurkar/squad` | 16,285,863 |
| `hotpotqa/hotpot_qa` (distractor) | 359,248,793 |
| **Total** | **375,534,656** (~358 MiB / ~376 MB) |

Well under the 1GB cap. Note that requesting `split="validation"` alone
did not limit the *download* for either dataset -- both are legacy
script-based HF datasets whose `download_and_prepare` step fetches the
full source files (covering all splits) regardless of which split is
requested; only the *local Arrow materialization* was validation-only
where avoidable. This is why the downloaded total (~376MB) is larger than
the ~29MB the HF `datasets-server` size API reports for the validation
splits' parquet mirrors alone -- that API describes a parquet-converted
mirror, not the original source files these particular datasets actually
ship with.

The larger transient local cache created while extracting this data
(~1GB combined raw + Arrow-materialized) was **not** committed anywhere
and was deleted after extraction; only the ~1.5MB of JSONL below is part
of this repo.

## Files

- `squad_qa1.jsonl` -- 300 `{id, question, context, answer}` examples,
  deduplicated by context, randomly sampled (seed 0) from SQuAD v1.1's
  10,570-example validation split.
- `hotpotqa_qa2.jsonl` -- 200 `{id, question, answer, titles,
  paragraphs}` examples, randomly sampled (seed 0) from HotpotQA
  distractor's 7,405-example validation split. `paragraphs` is the full
  list of ~10 context paragraphs HotpotQA itself provides (a mix of the
  2 "supporting fact" paragraphs and distractors); `tasks/ruler_qa.py`
  pads further with paragraphs from other examples only when a target
  seq_len exceeds what's already there.

## Regenerating

```
pip install datasets   # not in requirements.txt -- only needed here
python -m victor.eval.scripts.build_ruler_qa_data
```

On Windows, if this hits a `MAX_PATH`-style error from the `datasets`
cache's lock-file paths, set `HF_HOME` to a short path first (e.g.
`set HF_HOME=C:\ev\hf_cache`) -- same class of issue as the lm-eval
install caveat in `victor/eval/README.md`.
