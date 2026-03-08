# Compiled Core ML Runtime Findings

Date: 2026-03-07
Models:
- `rollout10_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `rollout5_pi0_base_bf16_aloha_obs_frozen.mlpackage`

## Goal

Check whether the public Core ML `compile_model()` / `CompiledMLModel(...)` path can reduce the startup cost that was previously observed on direct `MLModel(...)` load.

## New script

- `openpi/scripts/profile_compiled_coreml_runtime.py`

## CPU_ONLY

### First run with compile + load

Artifact:
- `openpi/artifacts/runtime_compiled/rollout10_pi0_base_bf16_aloha_obs_compiled_cpu_only.json`

Observed:
- `compile_sec = 1.209784`
- `load_sec = 52.617905`

Interpretation:
- generating the `.mlmodelc` itself is cheap
- the first `CompiledMLModel(...)` load is still expensive

### Second run, reuse existing `.mlmodelc`, load only

Artifact:
- `openpi/artifacts/runtime_compiled/rollout10_pi0_base_bf16_aloha_obs_compiled_cpu_only_load_only.json`

Observed:
- `compile_needed = false`
- `load_sec = 0.399792`

Interpretation:
- once the compiled model is already materialized and reusable, public Core ML load becomes cheap on `cpu_only`
- this is a strong signal that a sidecar / precompiled deployment path is worth considering for warm-start scenarios

Important note:
- this result comes from direct reuse of the same compiled model path
- it should not be compared directly against alias/symlink trace runs, which intentionally force a fresh backend materialization path for diagnostics

## CPU_AND_NE

Artifact:
- `openpi/artifacts/runtime_compiled/rollout10_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout10_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_trace.json`

Observed:
- `compile_sec = 1.135484`
- no `load_sec` was produced before the run was stopped

Interpretation:
- precompiling to `.mlmodelc` does not yet remove the `cpu_and_ne` load bottleneck
- the remaining blocking cost is still on the ANE-side load path, not on `compile_model()` itself

Additional trace result:
- child process remained in `stage = before_load` for the full `60s` trace window
- during that window, Core ML materialized:
  - `.../main/main_ane/ane_mil_model/model.mil`
  - `.../main/main_ane/ane_mil_model/weights1.bin`
- observed sizes reached roughly:
  - `model.mil ~= 2.5MB`
  - `weights1.bin ~= 645.6MB`

Interpretation:
- the `CPU_AND_NE` bottleneck is not an empty hang
- the runtime is actively materializing ANE-specific load artifacts, then failing to complete load within the trace window

Warm retry result:
- `openpi/artifacts/runtime_compiled/rollout10_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_load_only_retry.json`
- `compile_needed = false`
- no `load_sec` was produced

Interpretation:
- even after the compiled model already exists and the cache has been exercised once, `CPU_AND_NE` still does not behave like a cheap warm path on this machine

## CPU_ONLY trace contrast

Artifact:
- `openpi/artifacts/runtime_compiled/rollout10_pi0_base_bf16_aloha_obs_compiled_cpu_only_trace.json`

Observed:
- child also remained in `before_load` during the short `15s` trace window
- but the cache-side materialization pattern was different:
  - `.../main/main_bnns`
  - no `main_ane/ane_mil_model` subtree was observed in this trace

Interpretation:
- `CPU_ONLY` and `CPU_AND_NE` diverge into different backend materialization paths very early
- this supports the current view that the unresolved load problem is ANE-path-specific, not a generic compiled-model issue

Important note:
- the trace script uses a unique alias path on purpose, so these traces are diagnostic and intentionally bias toward re-materialization
- this is why the `CPU_ONLY` trace can still time out even though direct warm reuse on the exact same `.mlmodelc` path was fast

## Main conclusion

For the public Core ML path on this machine:

1. `compile_model()` is not the problem.
2. `cpu_only` can benefit materially from reusing an existing `.mlmodelc`.
3. `cpu_and_ne` is still blocked in the compiled-model load phase.

## Practical implication

If we stay on the public Core ML route, the most promising next direction is:

- treat `.mlmodelc` as a reusable deployment artifact
- focus ANE investigation specifically on `CompiledMLModel(..., CPU_AND_NE)` load behavior
- avoid spending more time on raw `.mlpackage -> MLModel(...)` cold-start measurements, since they now appear to conflate one-time materialization with actual warm runtime cost

## rollout5 aloha_obs follow-up

### Export staging

Artifacts:
- `openpi/artifacts/rollout5_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `openpi/artifacts/rollout5_pi0_base_bf16_aloha_obs_frozen.json`
- `openpi/artifacts/runtime_compiled/rollout5_pi0_base_bf16_aloha_obs_export_progress.json`

Observed:
- `after_load_model = 189.958809s`
- `after_build_example_inputs = 291.094912s`
- `after_export = 454.043397s`
- `done = 454.080237s`
- derived stage costs:
  - model load: `~189.96s`
  - observation prefix / example construction: `~101.14s`
  - Core ML trace + convert + save: `~162.95s`

Interpretation:
- on the real `aloha_obs` prefix, export time is dominated first by PyTorch checkpoint load, then by prefix construction
- the Core ML conversion itself is also substantial, but it is not the only cold-start cost

### CPU_AND_NE warm compiled path

Artifacts:
- `openpi/artifacts/runtime_compiled/rollout5_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout5_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_reuse.json`

Observed:
- first compiled load-only:
  - `compile_sec = 0.806987`
  - `load_sec = 63.566388`
- warm load + predict:
  - `load_sec = 0.392653`
  - `first_predict_sec = 0.130797`
  - `benchmark_ms_per_iter = 119.959`

Interpretation:
- unlike `rollout10`, `rollout5 + aloha_obs` does reach a viable warm `CPU_AND_NE` path on this machine
- the first compiled `CPU_AND_NE` load is still much heavier than `CPU_ONLY`, but the warm path is real

### CPU_ONLY comparison

Artifacts:
- `openpi/artifacts/runtime_compiled/rollout5_pi0_base_bf16_aloha_obs_compiled_cpu_only_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout5_pi0_base_bf16_aloha_obs_compiled_cpu_only_reuse.json`

Observed:
- first compiled run:
  - `compile_sec = 0.806710`
  - `load_sec = 21.945925`
- warm reuse:
  - `load_sec = 0.253655`
  - `first_predict_sec = 0.687905`
  - `benchmark_ms_per_iter = 263.537`

Interpretation:
- on `rollout5 + aloha_obs`, warm `CPU_AND_NE` has slightly slower load than warm `CPU_ONLY`
- but `CPU_AND_NE` is materially faster for actual prediction:
  - `first_predict_sec`: `0.131s` vs `0.688s`
  - steady-state: `120.0ms` vs `263.5ms`

## Updated conclusion

The public compiled-model story is now split by rollout size and graph complexity, even after aligning on a real observation prefix:

1. `rollout5 + aloha_obs`
   - `CPU_AND_NE` first compiled load is slower than `CPU_ONLY` (`63.6s` vs `21.9s`)
   - but the warm `CPU_AND_NE` path is viable
   - and it is meaningfully faster than warm `CPU_ONLY` for prediction
2. `rollout10`
   - `CPU_ONLY` warm path is viable
   - `CPU_AND_NE` remains blocked in compiled-model load

This suggests the current bottleneck is not simply \"ANE never works\".
It is more specific:

- there appears to be a size/complexity threshold beyond which `CPU_AND_NE` compiled load becomes unstable or impractically slow on this machine

## rollout6 and rollout8 scan

Artifacts:
- `openpi/artifacts/rollout6_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_frozen.mlpackage`
- `openpi/artifacts/runtime_compiled/rollout6_pi0_base_bf16_aloha_obs_export_progress.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_export_progress.json`
- `openpi/artifacts/runtime_compiled/rollout6_pi0_base_bf16_aloha_obs_compiled_cpu_only_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout6_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout6_pi0_base_bf16_aloha_obs_compiled_cpu_only_reuse.json`
- `openpi/artifacts/runtime_compiled/rollout6_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_reuse.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_compiled_cpu_only_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_load_only.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_compiled_cpu_only_reuse.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_compiled_cpu_and_ne_reuse.json`

Observed export staging:
- `rollout6`
  - `after_load_model = 173.319601s`
  - `after_build_example_inputs = 278.496049s`
  - `done = 441.768260s`
- `rollout8`
  - `after_load_model = 182.729480s`
  - `after_build_example_inputs = 278.755002s`
  - `done = 526.490163s`

Interpretation:
- model load and observation-prefix construction remain roughly flat from `rollout5` through `rollout8`
- the growth is primarily in the Core ML conversion stage

Observed first compiled load-only:
- `rollout6`
  - `cpu_only load_sec = 30.385987`
  - `cpu_and_ne load_sec = 79.525939`
- `rollout8`
  - `cpu_only load_sec = 35.303994`
  - `cpu_and_ne load_sec = 101.889255`

Observed warm reuse:
- `rollout6`
  - `cpu_only load_sec = 0.270128`
  - `cpu_only benchmark_ms_per_iter = 281.742`
  - `cpu_and_ne load_sec = 0.314322`
  - `cpu_and_ne benchmark_ms_per_iter = 126.615`
- `rollout8`
  - `cpu_only load_sec = 0.385429`
  - `cpu_only benchmark_ms_per_iter = 457.132`
  - `cpu_and_ne load_sec = 0.456303`
  - `cpu_and_ne benchmark_ms_per_iter = 166.175`

Interpretation:
- `CPU_AND_NE` remains viable through `rollout8` on warm reuse
- the first compiled `CPU_AND_NE` load cost keeps growing with rollout depth:
  - `rollout5`: `63.6s`
  - `rollout6`: `79.5s`
  - `rollout8`: `101.9s`
  - `rollout10`: did not complete in the earlier run
- warm prediction still clearly favors `CPU_AND_NE`:
  - `rollout6`: `126.6ms` vs `281.7ms`
  - `rollout8`: `166.2ms` vs `457.1ms`

Refined threshold view:
- the current machine does not show a hard failure boundary at `rollout6`
 
## dynamic rollout8 packed fp16 ablation

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16_compile_only.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16_compiled_cpu_and_ne_trace.json`

Observed:
- packed dynamic interface reduces inputs from `40` to `6`
- compiled package input shapes are:
  - `x_init [1, 50, 32]`
  - `prefix_pad_masks [1, 816]`
  - `prefix_offsets [1, 1]`
  - `state_workaround [1, 32]`
  - `key_cache_packed [18, 1, 1, 816, 256]`
  - `value_cache_packed [18, 1, 1, 816, 256]`
- `cpu_only` compile-only check:
  - `compile_sec = 0.964920`
  - `load_sec = 43.591913`
- `CPU_AND_NE` compiled trace:
  - `status = completed`
  - `load_sec = 93.369508`
  - path still lowers through `main/multiprocedure/...`
  - final cache still includes `main/main_bnns/...`

Interpretation:
- packing KV inputs is **not sufficient** to move the dynamic graph back onto the frozen `main/main_ane/...` path
- but it is sufficient to make the packed fp16 dynamic load complete reliably on `CPU_AND_NE`
- this shifts the leading hypothesis:
  - input-surface explosion matters for load cost and viability
  - but the stronger remaining trigger for `multiprocedure` is likely the dynamic mask / position-id preparation shell

## dynamic rollout8 packed-const-aux fp16 ablation

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16_compile_only.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16_compiled_cpu_and_ne_trace.json`

Observed:
- dynamic interface is reduced to `4` inputs:
  - `x_init`
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- `prefix_pad_masks` and `prefix_offsets` are frozen into the graph
- `cpu_only` compile-only check:
  - `compile_sec = 0.942870`
  - `load_sec = 72.381344`
- `CPU_AND_NE` compiled trace:
  - `status = completed`
  - `load_sec = 82.776251`
  - primary path now materializes through `main/main_ane/...`
  - final cache still contains a side `main/main_bnns/...` subtree

Interpretation:
- this is the first dynamic-style ablation that returns to the frozen-style `main_ane` path
- the decisive structural change is not merely fewer inputs
- the decisive change is freezing the prefix-preparation auxiliaries that were previously built at runtime

Updated mainline conclusion:
- the strongest current explanation for `multiprocedure` is the runtime prefix-preparation shell, especially dynamic mask and position-id construction
- if those auxiliaries are frozen, a packed dynamic-style rollout can again take the direct `main_ane` path

### packed-const-aux actual-feed runtime

Artifacts:
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed.npz`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_feed_runtime_cpu_and_ne.json`

Observed:
- compiled-model reuse:
  - `compile_needed = false`
  - `load_sec = 78.851434`
- actual feed prediction:
  - `first_predict_sec = 0.201833`
  - `benchmark_ms_per_iter = 169.200056`

Interpretation:
- the `main_ane` path is not only a load-time diagnostic artifact
- it remains viable through actual prediction on real packed prefix feed
- steady-state runtime is now effectively aligned with the existing frozen `rollout8 + CPU_AND_NE` baseline on this machine
- `rollout8` is still on the usable side for warm reuse
- the practical instability boundary now appears narrower:
  - somewhere between `rollout8` and `rollout10` for `CPU_AND_NE` first compiled load

## dynamic rollout8 with actual feed

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.mlpackage`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed.npz`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed_runtime.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_feed_runtime_cpu_and_ne.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_feed_cpu_and_ne.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_cpu_and_ne_trace.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_frozen_compiled_cpu_and_ne_trace.json`
- `openpi/artifacts/runtime_compiled/rollout8_dynamic_vs_frozen_compiled_trace.md`

Observed:
- real `FlatPrefixContext + x_init` has been successfully materialized as a reusable feed artifact
- dynamic actual-feed `cpu_only` runtime is viable:
  - `runtime_load_sec = 36.911`
  - `first_predict_sec = 0.732`
  - `benchmark_ms_per_iter = 346.454`
- dynamic actual-feed `cpu_and_ne` remains blocked before `first_predict`
- switching to `CompiledMLModel(..., CPU_AND_NE)` does not remove the blocker:
  - `compile_sec = 1.098005`
  - load still does not complete

Trace-specific finding:
- same-depth frozen and dynamic traces have now both been captured
- frozen `rollout8`:
  - follows `main/main_ane/...`
  - completes load in about `69.09s`
- dynamic `rollout8`:
  - does not follow the earlier frozen-model `main_ane/...` subtree
  - instead it materializes:
  - `.../main/multiprocedure/ane_mil_model/model.mil`
  - `.../main/multiprocedure/ane_mil_model/weights1.bin`
- near timeout it also produces:
  - `.../main/multiprocedure/model.anehash`
  - `.../main/main_bnns/bnns_program.bnnsir`
- the child still remains at `stage = before_load` after `95s`

Interpretation:
- the remaining blocker for the hybrid dynamic bridge is not PyTorch prefix construction
- it is not feed flattening
- it is not `.mlmodelc` precompilation
- it is a dynamic-path-specific compiled load stall, and that stall appears to involve a `multiprocedure` backend path rather than the earlier plain `main_ane` path

## dynamic rollout8 fp16 ablation

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16_cpu_and_ne.mlmodelc`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16_compiled_cpu_and_ne_trace.json`
- `openpi/artifacts/runtime_compiled/rollout8_dynamic_fp16_compiled_trace.md`

Observed:
- the fp16 dynamic variant still lowers through `main/multiprocedure/...`
- it still produces `main/main_bnns/...` in the compiled bundle
- but unlike the earlier dynamic fp32 variant, the compiled `CPU_AND_NE` load completes:
  - `load_sec = 92.740236`

Interpretation:
- removing the runtime cast shell is not sufficient to move the dynamic graph off `multiprocedure`
- therefore, runtime casts are not the sole trigger for `multiprocedure`
- however, runtime casts do appear to contribute materially to load viability / cost, because the fp16 dynamic variant completes where the fp32 dynamic variant previously timed out in the same 95s trace window

Refined view:
- likely primary trigger:
  - large flat-input surface
  - dynamic mask / position-id preparation
- likely secondary amplifier:
  - runtime fp32/int -> fp16 cast shell on live inputs
