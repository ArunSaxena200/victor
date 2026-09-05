import torch

from victor.eval.dummy_model import DummyGrowingMemoryRNN, DummyRNN
from victor.eval.model_interface import SequenceModel


def test_dummy_rnn_output_shape_and_protocol():
    model = DummyRNN(vocab_size=50, hidden_size=8, seed=0)
    assert isinstance(model, SequenceModel)
    input_ids = torch.randint(0, 50, (3, 12))
    logits = model(input_ids)
    assert logits.shape == (3, 12, 50)


def test_dummy_rnn_deterministic_given_seed():
    input_ids = torch.randint(0, 50, (2, 10))
    m1 = DummyRNN(vocab_size=50, hidden_size=8, seed=123)
    m2 = DummyRNN(vocab_size=50, hidden_size=8, seed=123)
    assert torch.allclose(m1(input_ids), m2(input_ids))


def test_dummy_growing_memory_rnn_output_shape_and_protocol():
    model = DummyGrowingMemoryRNN(
        vocab_size=50, hidden_size=8, checkpoint_every=4, seed=0
    )
    assert isinstance(model, SequenceModel)
    input_ids = torch.randint(0, 50, (2, 17))  # spans multiple checkpoint boundaries
    logits = model(input_ids)
    assert logits.shape == (2, 17, 50)


def test_dummy_growing_memory_rnn_deterministic_given_seed():
    input_ids = torch.randint(0, 50, (2, 17))
    m1 = DummyGrowingMemoryRNN(vocab_size=50, hidden_size=8, seed=7)
    m2 = DummyGrowingMemoryRNN(vocab_size=50, hidden_size=8, seed=7)
    assert torch.allclose(m1(input_ids), m2(input_ids))
