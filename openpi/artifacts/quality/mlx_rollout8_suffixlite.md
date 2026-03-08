# MLX rollout8 suffixlite prototype

Date: 2026-03-07

## What changed from the first surrogate

This prototype is tighter than `mlx_rollout8_surrogate`.

It still does not implement the full transformer attention core, but it now keeps more of the real `openpi` suffix path:

- real `pi0_base_pytorch_bf16` checkpoint is loaded with PyTorch
- real `aloha_obs` prefix is prepared with PyTorch
- real non-`pi05` suffix embedding path is implemented with `MLX`
  - real `state_proj`
  - real `action_in_proj`
  - real sinusoidal timestep embedding
  - real `action_time_mlp_in`
  - real `action_time_mlp_out`
  - real `action_out_proj`
- only the missing transformer attention core is replaced by a lightweight frozen hidden core

## Inputs

- config: `pi0_aloha_sim`
- checkpoint: `pi0_base_pytorch_bf16`
- observation: `artifacts/observations/aloha_sim_row000000.npz`
- rollout steps: `8`
- output json: `artifacts/quality/mlx_rollout8_suffixlite.json`

## Result

- `load_sec = 189.293341`
- `prefix_sec = 70.600951`
- `build_sec = 0.234994`
- `first_sec = 1.720093`
- `benchmark_ms_per_iter = 0.608815`
- `output_shape = [1, 50, 32]`
- `width = 1024`

## Comparison to the earlier surrogate

Earlier surrogate:

- `first_sec = 0.092311`
- `benchmark_ms_per_iter = 0.358048`

Suffixlite prototype:

- `first_sec = 1.720093`
- `benchmark_ms_per_iter = 0.608815`

This is slower than the first surrogate, which is expected.
The kernel now includes much more of the real suffix-side math.

## Interpretation

What this does show:

- a tighter native `MLX` rollout8 kernel is feasible on this machine
- the real suffix embedding path can be expressed with `MLX` using real model weights
- the missing piece is now more clearly the transformer attention/core path, not the surrounding suffix-side projections

What this still does not show:

- it does not prove `MLX` beats `ANE`
- it does not implement the real prefix KV attention path
- it does not replace the current Core ML benchmark line

## Current value

This prototype moves the `MLX` line forward from:

- “runtime is installed”
- and then “there is a generic surrogate loop”

to:

- “there is now a native `MLX` rollout8 kernel that already contains the real suffix embedding path and real output projection”

The next meaningful step, if this line continues, is to replace part of the current hidden-core surrogate with a closer approximation to the real transformer block behavior.
