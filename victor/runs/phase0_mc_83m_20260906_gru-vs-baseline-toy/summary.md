# phase0_mc_83m_20260906_gru-vs-baseline-toy

Phase 1 training orchestrator run. Trained MC (6,520,593 params) and a matched baseline (6,508,113 params, same embed_dim/hidden_size/backbone, no MC layer) for 40 steps on identical batches drawn from victor/data/samples/tokens/fineweb_sample.bin. Final train loss: mc=10.7251, baseline=9.8145. Both final checkpoints were reloaded via victor.eval.model_interface.load_checkpoint and verified to reproduce the in-memory models' outputs exactly.

| model | architecture | task | sequence length | metric | value | n_samples |
| --- | --- | --- | --- | --- | --- | --- |
| mc | mc | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| mc | mc | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| baseline | baseline_rnn | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| baseline | baseline_rnn | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| mc | mc | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| mc | mc | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| baseline | baseline_rnn | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| baseline | baseline_rnn | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
