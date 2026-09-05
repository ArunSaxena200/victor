"""A minimal, self-contained whitespace tokenizer.

This exists only so the lm-evaluation-harness integration (model_wrapper.py)
can be exercised end-to-end without depending on a real tokenizer library
or a real trained vocabulary -- Victor-Data owns the real
tokenization pipeline; once a real tokenizer is available, swap it in via
the `Tokenizer` protocol below instead of `ToyWordTokenizer`.

Splitting is whitespace-only (`str.split()`), so callers must ensure any
continuation text used with the LM wrapper's loglikelihood scoring starts
with a leading space (so it forms its own token boundary) -- this matches
how the bundled synthetic_recall task's `choices` are written.
"""

from __future__ import annotations

from typing import Protocol


class Tokenizer(Protocol):
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


class ToyWordTokenizer:
    """Whitespace word-level tokenizer with a fixed vocabulary.

    id 0 is reserved as the pad/prefix/BOS-equivalent token (see
    model_wrapper.py's use of `prefix_token_id`); id 1 is <unk>.
    """

    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, words: list[str]) -> None:
        unique_words = sorted(set(words))
        self._id_to_word = ["<pad>", "<unk>"] + unique_words
        self._word_to_id = {w: i for i, w in enumerate(self._id_to_word)}
        self.vocab_size = len(self._id_to_word)

    @classmethod
    def from_texts(cls, texts: list[str]) -> ToyWordTokenizer:
        words: list[str] = []
        for t in texts:
            words.extend(t.split())
        return cls(words)

    def encode(self, text: str) -> list[int]:
        return [self._word_to_id.get(w, self.UNK_ID) for w in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(
            self._id_to_word[i] if 0 <= i < len(self._id_to_word) else "<unk>"
            for i in ids
        )
