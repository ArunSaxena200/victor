import json

from victor.eval.results import (
    ResultRecord,
    format_comparison_table,
    format_comparison_table_csv,
    records_from_jsonl,
    records_to_jsonl,
)


def _sample_records() -> list[ResultRecord]:
    return [
        ResultRecord(
            model="dummy_rnn",
            architecture="dummy_baseline_rnn",
            task="needle_haystack",
            seq_len=16,
            metric_name="recall_accuracy",
            metric_value=0.5,
            n_samples=32,
        ),
        ResultRecord(
            model="dummy_mc",
            architecture="dummy_growing_memory",
            task="needle_haystack",
            seq_len=16,
            metric_name="recall_accuracy",
            metric_value=0.75,
            n_samples=32,
        ),
    ]


def test_format_comparison_table_has_header_and_rows():
    table = format_comparison_table(_sample_records())
    lines = table.splitlines()
    assert lines[0].startswith("| model")
    assert "sequence length" in lines[0]
    assert "metric" in lines[0]
    assert len(lines) == 2 + len(_sample_records())  # header + separator + rows


def test_format_comparison_table_empty():
    assert format_comparison_table([]) == "_(no results)_"


def test_format_comparison_table_does_not_reorder_or_annotate_rows():
    records = _sample_records()
    table = format_comparison_table(records)
    # Row order must match input order -- no implicit ranking/sorting by
    # value, and no "winner" annotation string anywhere in the output.
    first_row_line = table.splitlines()[2]
    assert "dummy_rnn" in first_row_line
    for banned in ("beats", "winner", "loses to", " best", " worst"):
        assert banned not in table.lower()


def test_format_comparison_table_csv_round_trips_columns():
    csv_text = format_comparison_table_csv(_sample_records())
    header = csv_text.splitlines()[0]
    assert (
        header == "model,architecture,task,seq_len,metric_name,metric_value,n_samples"
    )


def test_records_to_jsonl_and_back(tmp_path):
    records = _sample_records()
    path = tmp_path / "metrics.jsonl"
    records_to_jsonl(records, path, mode="w")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(records)
    assert json.loads(lines[0])["metric_name"] == "recall_accuracy"

    loaded = records_from_jsonl(path)
    assert loaded == records


def test_records_to_jsonl_append_mode(tmp_path):
    path = tmp_path / "metrics.jsonl"
    records_to_jsonl(_sample_records()[:1], path, mode="w")
    records_to_jsonl(_sample_records()[1:], path, mode="a")
    loaded = records_from_jsonl(path)
    assert len(loaded) == 2
