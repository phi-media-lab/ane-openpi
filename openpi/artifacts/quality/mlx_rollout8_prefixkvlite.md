# MLX rollout8 prefixkvlite prototype

Date: 2026-03-07

## What changed from `blocklite`

This prototype keeps the same real suffix path and one real `Gemma` expert block, but replaces the synthetic prefix approximation with the real first-layer prefix KV cache from `prepare_prefix()`.

Compared with `mlx_rollout8_blocklite`, it now includes:

- real `prepare_prefix()`
- real first-layer prefix key cache
- real first-layer prefix value cache
- suffix queries attending over `prefix KV + causal suffix KV`

So this is the first native `MLX` prototype in the repo that includes actual prefix KV interaction.

## Inputs

- config: `pi0_aloha_sim`
- checkpoint: `pi0_base_pytorch_bf16`
- observation: `artifacts/observations/aloha_sim_row000000.npz`
- rollout steps: `8`
- output json: `artifacts/quality/mlx_rollout8_prefixkvlite.json`

## Result

- `load_sec = 292.709091`
- `prefix_sec = 66.851778`
- `build_sec = 0.651914`
- `first_sec = 0.589185`
- `benchmark_ms_per_iter = 2.957458`
- `output_shape = [1, 50, 32]`
- `prefix_len = 816`
- `suffix_len = 51`
- `total_kv_len = 867`

## Comparison

Earlier prototypes:

- `surrogate`
  - `benchmark_ms_per_iter = 0.358048`
- `suffixlite`
  - `benchmark_ms_per_iter = 0.608815`
- `blocklite`
  - `benchmark_ms_per_iter = 2.315440`
- `prefixkvlite`
  - `benchmark_ms_per_iter = 2.957458`

This is again slower than the earlier MLX prototypes, which is expected.
It now contains the real first-layer prefix KV interaction instead of a compressed prefix surrogate.

## Interpretation

What this shows:

- native `MLX` can execute a rollout8 kernel with:
  - real suffix embeddings
  - one real `Gemma` expert block
  - real first-layer prefix KV interaction
- the `MLX` line is no longer blocked on either suffix-side projections or on the first prefix-cache handoff
- the remaining gap is now much more specific: multi-layer expert stack and full cache propagation across layers

What this still does not show:

- it does not prove `MLX` beats `ANE`
- it does not implement the full `openpi` suffix stack
- it only uses the first-layer prefix KV cache, not the full multi-layer cache path

## Current value

This moves the `MLX` line to the first prototype that captures the main structural split in the ANE work:

- frozen real prefix
- repeated rollout loop
- real prefix KV interaction

The next meaningful step, if this line continues, is not another generic surrogate.
It is to decide whether to:

- add a second real block with its own real prefix KV layer cache, or
- stop here and conclude that the feasibility question has already been answered well enough for this machine.
