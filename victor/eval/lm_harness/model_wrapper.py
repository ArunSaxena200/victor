"""Adapts a `SequenceModel` (model_interface.py) into lm-evaluation-harness's
`LM` interface, and a standalone perplexity helper that plugs into the same
`ResultRecord` comparison table as every other task in this package.

This is the integration point for "how a model checkpoint would be plugged
into lm-eval": once Victor-Model's checkpoint format is agreed and
`model_interface.load_checkpoint` is implemented, the exact same
`SequenceModelLM` wrapper below works unchanged -- only the `model=`
argument passed to its constructor changes from a dummy model to a loaded
checkpoint.

`lm_eval` is an optional dependency (see requirements.txt / README for the
Windows long-path install caveat). Importing this module without it
installed raises a clear ImportError only when a wrapper class is actually
instantiated, not at import time, so the rest of victor/eval stays usable
without lm-eval present.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..model_interface import SequenceModel
from ..results import ResultRecord
from .tokenizer import Tokenizer

try:
    from lm_eval.api.model import LM as _LmEvalLM

    _LM_EVAL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when lm_eval is absent
    _LmEvalLM = object
    _LM_EVAL_AVAILABLE = False


def require_lm_eval() -> None:
    if not _LM_EVAL_AVAILABLE:
        raise ImportError(
            "lm-eval is not installed in this environment. See "
            "victor/eval/README.md for install instructions and a known "
            "Windows MAX_PATH workaround (a venv rooted at a short path)."
        )


class SequenceModelLM(_LmEvalLM):
    """lm-eval `LM` implementation backed by any `SequenceModel`.

    Notes/limitations (documented rather than hidden):
      - Uses `ToyWordTokenizer`-style whitespace tokenization by default;
        pass a real tokenizer via `tokenizer=` once Victor-Data's pipeline
        is available.
      - No KV-caching: `generate_until` re-runs the full sequence through
        `model()` at every generated token. Fine for the small toy models
        and short synthetic tasks this harness targets; would need
        revisiting for real-scale generation.
      - `max_length` truncates from the left (keeps the most recent
        tokens) when a request would otherwise exceed it.
    """

    def __init__(
        self,
        model: SequenceModel,
        tokenizer: Tokenizer,
        max_length: int = 512,
        prefix_token_id: int = 0,
    ) -> None:
        require_lm_eval()
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prefix_token_id = prefix_token_id

    def _encode_with_prefix(self, text: str) -> list[int]:
        return [self.prefix_token_id] + self.tokenizer.encode(text)

    def _truncate(self, ids: list[int]) -> list[int]:
        if len(ids) > self.max_length:
            return ids[-self.max_length :]
        return ids

    @torch.no_grad()
    def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        for req in requests:
            context, continuation = req.args
            context_ids = self._encode_with_prefix(context)
            full_ids = self._encode_with_prefix(context + continuation)
            cont_ids = full_ids[len(context_ids) :]

            if not cont_ids:
                results.append((0.0, True))
                continue

            full_ids = self._truncate(full_ids)
            # After truncation, recompute how many trailing ids are the
            # continuation (truncation only ever removes from the left).
            n_cont = min(len(cont_ids), len(full_ids))
            cont_ids = full_ids[-n_cont:]
            cont_start = len(full_ids) - n_cont

            input_ids = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
            logits = self.model(input_ids)[0]  # (seq_len, vocab)
            logprobs = torch.log_softmax(logits.float(), dim=-1)

            total_logprob = 0.0
            is_greedy = True
            for i, tok_id in enumerate(cont_ids):
                pos = cont_start + i - 1
                if pos < 0:
                    # Continuation token has no preceding context even
                    # after prepending the prefix token; cannot score it.
                    is_greedy = False
                    continue
                token_logprobs = logprobs[pos]
                total_logprob += token_logprobs[tok_id].item()
                if int(token_logprobs.argmax().item()) != tok_id:
                    is_greedy = False
            results.append((total_logprob, is_greedy))
        return results

    @torch.no_grad()
    def loglikelihood_rolling(self, requests: list[Any]) -> list[float]:
        results: list[float] = []
        for req in requests:
            (text,) = req.args
            ids = self._truncate(self._encode_with_prefix(text))
            if len(ids) < 2:
                results.append(0.0)
                continue
            input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            logits = self.model(input_ids)[0]
            logprobs = torch.log_softmax(logits.float(), dim=-1)
            total = sum(logprobs[i - 1, ids[i]].item() for i in range(1, len(ids)))
            results.append(total)
        return results

    @torch.no_grad()
    def generate_until(self, requests: list[Any]) -> list[str]:
        results: list[str] = []
        for req in requests:
            context, gen_kwargs = req.args
            gen_kwargs = gen_kwargs or {}
            until = gen_kwargs.get("until") or []
            if isinstance(until, str):
                until = [until]
            max_gen_toks = int(gen_kwargs.get("max_gen_toks", 32))

            ids = self._encode_with_prefix(context)
            generated_tokens: list[int] = []
            for _ in range(max_gen_toks):
                trunc_ids = self._truncate(ids)
                input_ids = torch.tensor(trunc_ids, dtype=torch.long).unsqueeze(0)
                logits = self.model(input_ids)[0]
                next_id = int(logits[-1].argmax().item())
                ids.append(next_id)
                generated_tokens.append(next_id)
                text_so_far = self.tokenizer.decode(generated_tokens)
                if any(u and u in text_so_far for u in until):
                    break
            results.append(self.tokenizer.decode(generated_tokens))
        return results


@torch.no_grad()
def compute_perplexity(
    model: SequenceModel,
    tokenizer: Tokenizer,
    texts: list[str],
    prefix_token_id: int = 0,
) -> tuple[float, int]:
    """Corpus-level perplexity of `texts` under `model`, independent of
    lm-eval's own aggregation (which uses its own metric names like
    "word_perplexity"). Returns (perplexity, n_tokens_scored) so it can be
    logged as a ResultRecord with metric_name="perplexity" per this
    project's shared metric-naming convention.
    """
    total_logprob = 0.0
    total_tokens = 0
    for text in texts:
        ids = [prefix_token_id] + tokenizer.encode(text)
        if len(ids) < 2:
            continue
        input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        logits = model(input_ids)[0]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        for i in range(1, len(ids)):
            total_logprob += logprobs[i - 1, ids[i]].item()
            total_tokens += 1
    if total_tokens == 0:
        return float("nan"), 0
    perplexity = math.exp(-total_logprob / total_tokens)
    return perplexity, total_tokens


def perplexity_result_record(
    model: SequenceModel,
    tokenizer: Tokenizer,
    texts: list[str],
    model_name: str,
    architecture: str,
    seq_len: int,
) -> ResultRecord:
    ppl, n_tokens = compute_perplexity(model, tokenizer, texts)
    return ResultRecord(
        model=model_name,
        architecture=architecture,
        task="lm_harness:perplexity",
        seq_len=seq_len,
        metric_name="perplexity",
        metric_value=ppl,
        n_samples=len(texts),
        extra={"n_tokens_scored": n_tokens},
    )
