# Infra config templates

All configs here are loaded via `victor.infra.config.loader.load_infra_config`,
which parses the shared `run:` / `distributed:` / `checkpoint:` / `wandb:` /
`cost:` schema (see `victor/infra/config/schema.py`) and enforces the
1-node/8-GPU human-approval gate in code (`RequiresHumanApprovalError`).

## Files

- `fsdp/phase1_single_node.yaml` — **default/example for Phase 1**
  (~125M params). Single node, up to 8 GPUs. Safe to load without
  triggering the approval gate.
- `deepspeed/phase1_zero2_single_node.json` + `.launch.yaml` — same scale,
  DeepSpeed ZeRO-2 alternative. The `.json` is DeepSpeed's native config
  format; the `.launch.yaml` carries the shared infra schema and points at
  the `.json` via `distributed.deepspeed_config_path`.
- `fsdp/phase2_multi_node_EXAMPLE_REQUIRES_APPROVAL.yaml` — **example
  only**, illustrating what a >1 node / >8 GPU Phase 2 config might look
  like. Loading it raises `RequiresHumanApprovalError` unless
  `distributed.human_approved_multi_node` is set to `true`, which must
  only happen after real project-lead sign-off on that specific config
  (see the file's header comment and `victor/docs/PROJECT.md`'s Spend
  Rule). Nothing has been launched or provisioned from this file.

None of these configs have been run against real multi-GPU or multi-node
hardware — this sandbox has no GPUs. Validate the launch mechanics (not
the scale) with `torchrun --nproc_per_node=2` on 2 local GPUs or a CPU
`gloo`-backend smoke test before trusting them on real hardware.

## Scaling to Phase 2 (350M-1B params)

Whether Phase 2 needs more than 1 node/8 GPUs depends on the final param
count and available per-GPU memory — a 350M model likely still fits in a
single 8xGPU node; a ~1B model may not, depending on GPU memory and batch
size. Deltas from the Phase 1 default, roughly in order of what to change
first:

1. **Try single-node first.** Increase `gpus_per_node` usage and rely on
   FSDP's `FULL_SHARD` (already the Phase 1 default) — this shards
   params/gradients/optimizer state across all GPUs in the node, which is
   usually enough headroom to go from 125M to 350M-1B before needing a
   second node.
2. **Enable `cpu_offload: true`** if a single node still OOMs — trades
   throughput for memory headroom, worth trying before adding nodes.
3. **Reduce `micro_batch_size`, increase `gradient_accumulation_steps`**
   to hold the effective batch size roughly constant while cutting
   per-GPU memory.
4. **Only if single-node truly isn't enough**, move to
   `sharding_strategy: HYBRID_SHARD` (shard within a node, replicate
   across nodes) and set `num_nodes > 1` — at which point the
   human-approval gate applies (see the flagged example config above).
   `HYBRID_SHARD` is generally preferred over plain `FULL_SHARD` across
   nodes because it keeps the expensive all-gather traffic within a node's
   fast interconnect (NVLink) and only replicates/reduces the smaller
   fully-sharded shards across the slower inter-node network.
5. **Checkpoint more frequently** (`save_every_n_steps` lower than Phase
   1's default) — more GPUs/nodes means a higher cost-per-hour of lost
   progress from any single failure.
6. **Re-run the cost estimate** (`victor/infra/telemetry/cost_throughput.py`)
   with the actual GPU type/count and a real `$/GPU-hour` before asking
   for sign-off — the placeholder rate in the example config is not a
   real price.

DeepSpeed scaling note: for ZeRO, moving from Phase 1 to Phase 2 typically
means considering ZeRO stage 3 (full parameter partitioning, not just
optimizer+gradient) if a single node can't fit the model even with stage
2, before considering multi-node.
