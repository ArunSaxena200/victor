from pathlib import Path

import pytest

from mc_data.config import (
    CurriculumConfig,
    CurriculumStage,
    DataPipelineConfig,
    load_config,
    save_config,
)


def test_curriculum_stage_rejects_bad_lengths():
    with pytest.raises(ValueError):
        CurriculumStage("bad", min_len=0, max_len=10)
    with pytest.raises(ValueError):
        CurriculumStage("bad", min_len=10, max_len=5)
    with pytest.raises(ValueError):
        CurriculumStage("bad", min_len=1, max_len=10, samples=0)


def test_curriculum_config_requires_samples_on_non_final_stages():
    with pytest.raises(ValueError):
        CurriculumConfig(
            stages=[
                CurriculumStage("a", 1, 10, samples=None),
                CurriculumStage("b", 10, 20, samples=None),
            ]
        )
    # Final stage may be samples=None; earlier ones must not be.
    CurriculumConfig(
        stages=[
            CurriculumStage("a", 1, 10, samples=5),
            CurriculumStage("b", 10, 20, samples=None),
        ]
    )


def test_curriculum_config_requires_at_least_one_stage():
    with pytest.raises(ValueError):
        CurriculumConfig(stages=[])


def test_fineweb_shard_url_format():
    config = DataPipelineConfig()
    url = config.source.shard_url(0)
    assert url == (
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb/resolve/main/"
        "sample/10BT/000_00000.parquet"
    )


def test_config_yaml_roundtrip(tmp_path: Path):
    config = DataPipelineConfig()
    config.download.max_docs_total = 123
    config.source.shard_indices = (0, 2, 5)
    path = tmp_path / "config.yaml"
    save_config(config, path)
    loaded = load_config(path)

    assert loaded.download.max_docs_total == 123
    assert loaded.source.shard_indices == (0, 2, 5)
    assert [s.name for s in loaded.curriculum.stages] == [
        s.name for s in config.curriculum.stages
    ]
