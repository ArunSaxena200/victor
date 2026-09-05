"""Thin wrapper around an off-the-shelf tokenizer (tiktoken's GPT-2 BPE).

No tokenizer is trained in this project -- per the Victor-Data brief we
reuse an existing tokenizer. GPT-2 BPE (via `tiktoken`) is chosen because
it is a well-established, dependency-light, byte-level BPE with a fixed
50257-token vocabulary and a single `<|endoftext|>` special token used as
a document separator, which is exactly what a causal-LM pretraining corpus
needs. Swapping to a different tiktoken/HuggingFace tokenizer later only
requires changing `TokenizerConfig.encoding_name` and re-running
`build_sample` -- no other module depends on GPT-2 specifically.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from .config import TokenizerConfig


@dataclass
class Tokenizer:
    """Encode/decode wrapper exposing exactly what the rest of mc_data and
    Victor-Model need: `encode`, `decode`, `vocab_size`, `eot_token`.
    """

    encoding_name: str
    _enc: tiktoken.Encoding

    @property
    def vocab_size(self) -> int:
        return self._enc.n_vocab

    @property
    def eot_token(self) -> int:
        """The `<|endoftext|>` token id, used as a document separator when
        concatenating documents into one token stream."""
        return self._enc.eot_token

    def encode(self, text: str) -> list[int]:
        """Encode `text` to token ids. Special tokens in the raw text (e.g.
        a literal "<|endoftext|>" substring appearing in scraped web text)
        are treated as ordinary text, not interpreted as the special token
        -- we only ever emit `eot_token` ourselves, between documents."""
        return self._enc.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)


def load_tokenizer(config: TokenizerConfig) -> Tokenizer:
    enc = tiktoken.get_encoding(config.encoding_name)
    return Tokenizer(encoding_name=config.encoding_name, _enc=enc)
