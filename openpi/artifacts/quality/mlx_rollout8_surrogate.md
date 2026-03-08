# MLX rollout8 surrogate prototype

Date: 2026-03-07

## What this is

This is the first native `MLX` rollout8 prototype on this machine.

It is intentionally narrow:

- real `pi0_base_pytorch_bf16` checkpoint is loaded with PyTorch
- real `aloha_obs` prefix is prepared with PyTorch
- a small set of frozen constants is derived from the real prefix context and real model weights
- the rollout loop itself is executed as a native `MLX` compiled kernel on `Device(gpu, 0)`

This is a surrogate kernel, not a full `openpi -> MLX` implementation.

## Inputs

- config: `pi0_aloha_sim`
- checkpoint: `pi0_base_pytorch_bf16`
- observation: `artifacts/observations/aloha_sim_row000000.npz`
- rollout steps: `8`
- output json: `artifacts/quality/mlx_rollout8_surrogate.json`

## Result

- `load_sec = 192.266435`
- `prefix_sec = 74.009979`
- `build_sec = 0.119027`
- `first_sec = 0.092311`
- `benchmark_ms_per_iter = 0.358048`
- `output_shape = [1, 50, 32]`

## Interpretation

What this does show:

- native `MLX` compiled execution is working on this machine
- the fixed-depth rollout loop shape used in the ANE experiments can be expressed and executed natively in `MLX`
- once constants are already on the MLX side, the loop body itself is cheap

What this does not show:

- it does not prove `MLX` beats `ANE`
- it does not implement the full `openpi` transformer or exact `suffix_step`
- it does not replace the current Core ML benchmark line

## Current value

This prototype removes one uncertainty:

- `MLX` is no longer just an installed runtime
- there is now a concrete native compiled rollout8 kernel prototype in the repo

The next meaningful step, if we continue this line, is not more surrogate benchmarking.
It is a tighter prototype that replaces the current hand-written surrogate with more of the real suffix computation.
