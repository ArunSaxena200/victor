from victor.eval.config import EvalRunConfig, ModelSpec, load_config, save_config
from victor.eval.logging_utils import create_run_dir, log_metrics, write_summary
from victor.eval.results import ResultRecord, records_from_jsonl


def test_run_name_matches_conventions_pattern():
    config = EvalRunConfig(
        phase="phase1",
        task="needle_haystack",
        model=ModelSpec(name="mc", architecture="mc", params="125m"),
        seq_lengths=[128],
        short_desc="baseline-vs-mc",
    )
    assert config.run_name("20260905") == "phase1_mc_125m_20260905_baseline-vs-mc"


def test_config_yaml_round_trip(tmp_path):
    config = EvalRunConfig(
        phase="phase0",
        task="needle_haystack",
        model=ModelSpec(
            name="dummy_rnn", architecture="dummy", params="toy", checkpoint_path=None
        ),
        seq_lengths=[16, 32],
        seed=7,
        short_desc="unit-test",
    )
    path = tmp_path / "config.yaml"
    save_config(config, path)
    loaded = load_config(path)
    assert loaded == config


def test_create_run_dir_writes_config_and_fills_date(tmp_path):
    config = EvalRunConfig(
        phase="phase0",
        task="needle_haystack",
        model=ModelSpec(name="dummy_rnn", architecture="dummy", params="toy"),
        seq_lengths=[16],
        short_desc="unit-test",
    )
    run_dir = create_run_dir(config, runs_root=tmp_path)
    assert (run_dir / "config.yaml").exists()
    assert config.date is not None
    assert run_dir.name == config.run_name(config.date)


def test_log_metrics_and_write_summary(tmp_path):
    config = EvalRunConfig(
        phase="phase0",
        task="needle_haystack",
        model=ModelSpec(name="dummy_rnn", architecture="dummy", params="toy"),
        seq_lengths=[16],
        short_desc="unit-test",
    )
    run_dir = create_run_dir(config, runs_root=tmp_path)
    records = [
        ResultRecord(
            model="dummy_rnn",
            architecture="dummy",
            task="needle_haystack",
            seq_len=16,
            metric_name="recall_accuracy",
            metric_value=0.5,
            n_samples=8,
        )
    ]
    log_metrics(run_dir, records)
    write_summary(run_dir, "# Test Summary\n")

    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "summary.md").exists()
    loaded = records_from_jsonl(run_dir / "metrics.jsonl")
    assert loaded == records
