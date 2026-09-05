import pytest

from victor.eval.model_interface import CheckpointSpec, load_checkpoint


def test_load_checkpoint_is_a_documented_stub():
    spec = CheckpointSpec(
        path="/does/not/exist", model_name="mc_125m", params="125m", architecture="mc"
    )
    with pytest.raises(NotImplementedError):
        load_checkpoint(spec)
