# MLX rollout8 blocklite prototype

Date: 2026-03-07

## What changed from `suffixlite`

This prototype keeps the same real checkpoint and real prefix preparation path, but pushes one layer deeper into the real transformer core.

Compared with `mlx_rollout8_suffixlite`, it now includes:

- real non-`pi05` suffix embedding path
- one real `Gemma` expert block with actual weights
  - input RMSNorm
  - self-attention projections
  - RoPE
  - causal attention over the suffix sequence
  - output projection
  - post-attention RMSNorm
  - MLP

It still does not use the real prefix KV cache.
Prefix information is still compressed into frozen `prefix_summary` constants.

## Inputs

- config: `pi0_aloha_sim`
- checkpoint: `pi0_base_pytorch_bf16`
- observation: `artifacts/observations/aloha_sim_row000000.npz`
- rollout steps: `8`
- output json: `artifacts/quality/mlx_rollout8_blocklite.json`

## Result

- `load_sec = 184.693539`
- `prefix_sec = 68.501230`
- `build_sec = 1.132357`
- `first_sec = 1.735404`
- `benchmark_ms_per_iter = 2.315440`
- `output_shape = [1, 50, 32]`
- `width = 1024`
- `num_heads = 8`
- `num_kv_heads = 1`
- `head_dim = 256`
- `seq_len = 51`

## Comparison

Earlier prototypes:

- `surrogate`
  - `benchmark_ms_per_iter = 0.358048`
- `suffixlite`
  - `benchmark_ms_per_iter = 0.608815`
- `blocklite`
  - `benchmark_ms_per_iter = 2.315440`

This is slower again, which is expected.
The prototype now contains a real attention/MLP block instead of just projection-side math.

## Interpretation

What this shows:

- native `MLX` can now execute a rollout8 kernel that includes real suffix embeddings and one real transformer block with actual weights
- the path from surrogate loop -> suffix projections -> one real block is viable on this machine
- the remaining gap is now much more specific: multi-layer expert stack and real prefix KV interaction

What this still does not show:

- it does not prove `MLX` beats `ANE`
- it does not implement the full `openpi` suffix stack
- it does not use the real prefix cache path

## Current value

This moves the `MLX` line from:

- runtime available
- surrogate rollout loop
- real suffix embedding path

to:

- real suffix embedding path plus one real transformer block

The next meaningful step, if this line continues, is to decide whether to:

- add a second real block, or
- start modeling real prefix KV interaction instead of stacking more suffix-only blocks
