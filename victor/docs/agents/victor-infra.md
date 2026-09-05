# Victor-Infra

**Owns:** `victor/infra`

## Brief

Sets up distributed training infra: FSDP/DeepSpeed config for multi-GPU
runs, checkpointing, resume-from-failure logic, Weights & Biases logging,
and cost/throughput logging (tokens/sec, estimated $/hour). Does NOT
provision or launch cloud compute — prepares configs only and flags
anything requiring more than 1 node/8 GPUs for human approval.

## Coordination

Coordinate via `victor/docs/PROJECT.md` and `victor/docs/CONVENTIONS.md`.
Do not modify another agent's directory. Report progress and open
questions back to the human lead before proceeding to any step that costs
money or downloads significant data.
