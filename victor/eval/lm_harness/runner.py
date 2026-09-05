"""Ties model_wrapper.py + the local synthetic_recall task together into one
callable that exercises real lm-evaluation-harness end-to-end.

See lm_harness/__init__.py and README.md for the Windows MAX_PATH install
caveat if `import lm_eval` fails in your environment.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ..model_interface import SequenceModel
from ..results import ResultRecord
from .model_wrapper import SequenceModelLM, perplexity_result_record, require_lm_eval
from .tokenizer import ToyWordTokenizer

TASK_DIR = Path(__file__).parent / "tasks" / "synthetic_recall"


def _build_synthetic_recall_task_dir(tmp_dir: Path) -> Path:
    """Materialize synthetic_recall's task YAML with an absolute data path
    substituted in, inside tmp_dir. lm-eval resolves dataset_kwargs paths
    relative to the current working directory rather than the YAML's own
    location, so the checked-in template is rendered per-run instead of
    hardcoding a machine-specific absolute path.
    """
    template = (TASK_DIR / "synthetic_recall.yaml.tmpl").read_text(encoding="utf-8")
    data_file = (TASK_DIR / "data.jsonl").resolve()
    rendered = template.replace("{DATA_FILE}", str(data_file).replace("\\", "/"))
    out_dir = tmp_dir / "synthetic_recall"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_recall.yaml").write_text(rendered, encoding="utf-8")
    return tmp_dir


def load_synthetic_recall_texts() -> list[str]:
    """Full context+answer strings, e.g. for the direct perplexity helper."""
    texts = []
    with (TASK_DIR / "data.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            texts.append(d["context"] + d["choices"][d["answer_index"]])
    return texts


def run_lm_eval_smoke(
    model: SequenceModel,
    model_name: str,
    architecture: str,
    seq_len: int = 32,
) -> list[ResultRecord]:
    """Run the local synthetic_recall task through real lm-eval, plus a
    direct perplexity check, against `model`. Requires the `lm-eval` pip
    package to be importable (see README.md).

    Returns two ResultRecords:
      - task="lm_harness:synthetic_recall", metric_name="accuracy"
        (lm-eval's multiple_choice "acc" metric)
      - task="lm_harness:perplexity", metric_name="perplexity"
        (this project's own perplexity convention, computed directly
        rather than via lm-eval's differently-named ppl metrics)
    """
    require_lm_eval()
    import lm_eval
    from lm_eval.tasks import TaskManager

    texts = load_synthetic_recall_texts()
    tokenizer = ToyWordTokenizer.from_texts(texts)
    wrapped_model = SequenceModelLM(
        model=model, tokenizer=tokenizer, max_length=seq_len
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _build_synthetic_recall_task_dir(tmp_path)
        # include_defaults=False: skip scanning/importing lm-eval's large
        # bundled task library (hundreds of YAMLs, some requiring network
        # access to resolve). We only need our local custom task.
        task_manager = TaskManager(include_path=str(tmp_path), include_defaults=False)
        eval_results = lm_eval.simple_evaluate(
            model=wrapped_model,
            tasks=["synthetic_recall"],
            task_manager=task_manager,
            log_samples=False,
            verbosity="ERROR",
            confirm_run_unsafe_code=True,
        )

    task_results = eval_results["results"]["synthetic_recall"]
    acc = task_results.get("acc,none", task_results.get("acc"))

    records = [
        ResultRecord(
            model=model_name,
            architecture=architecture,
            task="lm_harness:synthetic_recall",
            seq_len=seq_len,
            metric_name="accuracy",
            metric_value=float(acc),
            n_samples=len(texts),
        ),
        perplexity_result_record(
            model, tokenizer, texts, model_name, architecture, seq_len
        ),
    ]
    return records
