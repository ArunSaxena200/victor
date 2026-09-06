import torch
import pytest

from victor.eval.model_interface import (
    CheckpointSpec,
    load_checkpoint,
    model_config_to_yaml,
)


def test_load_checkpoint_missing_model_config_yaml_raises_value_error(tmp_path):
    # A checkpoint saved without the model_config_yaml integration
    # convention (e.g. by code that hasn't adopted it) should fail loudly,
    # not silently build the wrong model.
    ckpt_path = tmp_path / "ckpt_step000000000000.pt"
    torch.save({"step": 0, "model": {}, "extra_state": {}}, ckpt_path)
    spec = CheckpointSpec(
        path=str(ckpt_path), model_name="mc_tiny", params="tiny", architecture="mc"
    )
    with pytest.raises(ValueError, match="model_config_yaml"):
        load_checkpoint(spec)


def test_load_checkpoint_round_trip_with_real_mc_model(tmp_path):
    # Full integration round trip: build a tiny real mc_model, save it via
    # Victor-Infra's CheckpointManager with the model_config_yaml
    # convention, then load it back through load_checkpoint and confirm it
    # produces correctly-shaped logits and matches the original weights.
    from mc_model import ModelConfig, build_baseline_model
    from victor.infra.checkpoint.checkpoint_manager import CheckpointManager

    config = ModelConfig(vocab_size=17, embed_dim=8, hidden_size=8, use_mc=False)
    model = build_baseline_model(config)

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_mgr = CheckpointManager(ckpt_dir, keep_last_n=None)
    ckpt_path = ckpt_mgr.save(
        step=0,
        model=model,
        extra_state={"model_config_yaml": model_config_to_yaml(config)},
    )

    spec = CheckpointSpec(
        path=str(ckpt_path), model_name="baseline_tiny", params="tiny",
        architecture="baseline_rnn",
    )
    loaded = load_checkpoint(spec)

    input_ids = torch.randint(0, 17, (2, 5))
    with torch.no_grad():
        expected_logits = model(input_ids)
        actual_logits = loaded(input_ids)
    assert actual_logits.shape == (2, 5, 17)
    assert torch.allclose(expected_logits, actual_logits)
