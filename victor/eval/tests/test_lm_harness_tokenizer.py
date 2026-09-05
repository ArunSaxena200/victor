from victor.eval.lm_harness.tokenizer import ToyWordTokenizer


def test_from_texts_round_trip():
    tok = ToyWordTokenizer.from_texts(["hello world", "hello there friend"])
    ids = tok.encode("hello world")
    assert tok.decode(ids) == "hello world"


def test_unknown_word_maps_to_unk():
    tok = ToyWordTokenizer.from_texts(["hello world"])
    ids = tok.encode("goodbye world")
    assert ids[0] == ToyWordTokenizer.UNK_ID
    assert tok.decode([ids[1]]) == "world"


def test_pad_and_unk_ids_reserved():
    tok = ToyWordTokenizer.from_texts(["a b c"])
    assert tok.decode([ToyWordTokenizer.PAD_ID]) == "<pad>"
    assert tok.decode([ToyWordTokenizer.UNK_ID]) == "<unk>"
