from mc_data.config import TokenizerConfig
from mc_data.tokenizer import load_tokenizer


def test_gpt2_tokenizer_roundtrip():
    tok = load_tokenizer(TokenizerConfig(encoding_name="gpt2"))
    text = "The quick brown fox jumps over the lazy dog. 1234!"
    ids = tok.encode(text)
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    assert tok.decode(ids) == text


def test_gpt2_vocab_size_and_eot():
    tok = load_tokenizer(TokenizerConfig(encoding_name="gpt2"))
    assert tok.vocab_size == 50257
    assert tok.eot_token == 50256
    assert tok.decode([tok.eot_token]) == "<|endoftext|>"


def test_literal_endoftext_in_text_is_treated_as_ordinary_text():
    tok = load_tokenizer(TokenizerConfig(encoding_name="gpt2"))
    text = "before <|endoftext|> after"
    ids = tok.encode(text)
    # Should not raise, and should not literally contain the special token
    # id (it's encoded as ordinary BPE pieces instead).
    assert tok.eot_token not in ids
    assert tok.decode(ids) == text
