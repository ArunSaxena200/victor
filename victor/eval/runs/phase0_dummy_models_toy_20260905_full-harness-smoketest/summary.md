# Full Harness Smoke Test

Combined run of needle_haystack, ruler_subset, and (if available) lm_harness and ruler_qa against randomly-initialized toy models (`victor/eval/dummy_model.py`) -- not a trained checkpoint. Numbers are reported as measured; no ranking or interpretation is implied.
_lm-evaluation-harness section skipped: `lm_eval` is not installed in this environment. See README.md for install instructions._


| model | architecture | task | sequence length | metric | value | n_samples |
| --- | --- | --- | --- | --- | --- | --- |
| dummy_rnn | dummy_baseline_rnn | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_single | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_single | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_multikey | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_multikey | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_multivalue | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_multivalue | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_multiquery | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:niah_multiquery | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:variable_tracking | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:variable_tracking | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:frequent_token | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_subset:frequent_token | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | needle_haystack | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | needle_haystack | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_single | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_single | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_multikey | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_multikey | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_multivalue | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_multivalue | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_multiquery | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:niah_multiquery | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:variable_tracking | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:variable_tracking | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:frequent_token | 16 | recall_accuracy | 0.0000 | 8 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_subset:frequent_token | 32 | recall_accuracy | 0.0000 | 8 |
| dummy_rnn | dummy_baseline_rnn | ruler_qa:qa_1_squad | 256 | accuracy | 0.0000 | 2 |
| dummy_rnn | dummy_baseline_rnn | ruler_qa:qa_2_hotpotqa | 256 | accuracy | 0.0000 | 2 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_qa:qa_1_squad | 256 | accuracy | 0.0000 | 2 |
| dummy_growing_memory_rnn | dummy_growing_memory | ruler_qa:qa_2_hotpotqa | 256 | accuracy | 0.0000 | 2 |
