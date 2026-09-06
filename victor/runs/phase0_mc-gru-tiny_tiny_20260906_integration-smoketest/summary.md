# Integration Smoke Test

Cross-agent wiring test (Model + Data + Infra + Eval), not a real experiment. The MC model was trained for only 20 steps on a tiny slice of Victor-Data's existing FineWeb sample (final train loss: 10.8137); the baseline and dummy models are untrained/random-init. Needle-in-haystack accuracy for all three is expected to be near chance level (~1/50257 for an untrained/barely-trained model) -- these numbers demonstrate the pipeline works end to end (real MC model -> checkpoint -> reload -> eval), not that MC improves recall. That question needs real Phase 1 training, which is out of scope for this smoke test.

| model | architecture | task | sequence length | metric | value | n_samples |
| --- | --- | --- | --- | --- | --- | --- |
| mc-gru-tiny (reloaded checkpoint) | mc | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| mc-gru-tiny (reloaded checkpoint) | mc | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| baseline-gru-tiny (untrained) | baseline_rnn | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| baseline-gru-tiny (untrained) | baseline_rnn | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
