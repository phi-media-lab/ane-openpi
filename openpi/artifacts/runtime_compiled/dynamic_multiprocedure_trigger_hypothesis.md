# dynamic rollout8 multiprocedure trigger hypothesis

Date: 2026-03-07

## Question

Which structures in the dynamic `rollout8` export are most likely responsible for pushing Core ML into the `multiprocedure` compiled path?

## Compared artifacts

- frozen package:
  - `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_frozen.mlpackage`
  - extracted MIL: `openpi/artifacts/runtime_compiled/rollout8_frozen_extract/compiled_extract/model.mil`
  - compiled trace: `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_frozen_compiled_cpu_and_ne_trace.json`
- dynamic package:
  - `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic.mlpackage`
  - extracted MIL: `openpi/artifacts/runtime_compiled/rollout8_dynamic_extract/compiled_extract/model.mil`
  - compiled trace: `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_cpu_and_ne_trace.json`

## What is ruled out

1. It is not rollout depth.
- Both models are `rollout8`.

2. It is not observation size.
- Both were exported from the same `aloha_obs` shape family (`prefix_len = 816`).

3. It is not a source-level multi-function MIL program.
- Both extracted `model.mil` files still show a single `func main<ios15>(...)` entry.
- There is no explicit multi-function or control-flow structure in the source MIL text.

This means `multiprocedure` is most likely introduced during backend lowering, not directly authored in the source MIL.

## Strongest structural differences

### 1. Input surface explosion

Frozen:
- 1 input: `x_init`

Dynamic:
- 40 inputs:
  - `x_init`
  - `prefix_pad_masks`
  - `prefix_offsets`
  - `state_workaround`
  - `key_cache_0..17`
  - `value_cache_0..17`

This is the largest and clearest graph-level difference.

### 2. Runtime cache and state casts

MIL op count comparison:

- frozen `cast`: `2`
- dynamic `cast`: `41`

The dynamic graph inserts many runtime casts from fp32/int inputs into the internal fp16 path, including:
- `key_cache_* -> fp16`
- `value_cache_* -> fp16`
- `state_workaround -> fp16`
- `x_init -> fp16`
- runtime-generated position/mask tensors

This is the strongest operator-level signal that the dynamic graph is no longer just “the same model with more inputs”; it is carrying a nontrivial input-normalization front end.

### 3. Runtime mask and position construction

The frozen graph bakes several prefix-dependent tensors into constants.
The dynamic graph instead constructs them at runtime, including:
- `prefix_pad_masks`
- `prefix_offsets`
- suffix position ids via runtime `add` / `sub`
- attention mask via `select`

MIL count differences that point to this:
- frozen `select`: `0`
- dynamic `select`: `1`
- frozen `sub`: `0`
- dynamic `sub`: `1`
- frozen `expand_dims`: `288`
- dynamic `expand_dims`: `294`
- frozen `concat`: `592`
- dynamic `concat`: `594`

None of these individually are large, but together they show that dynamic export adds a runtime prefix-preparation shell ahead of the core rollout math.

### 4. Prefix KV moved from constants to live inputs

BLOBFILE references:
- frozen: `223`
- dynamic: `188`

Interpretation:
- frozen stores more prefix-derived material directly in `weight.bin`
- dynamic removes some baked prefix tensors from constants and replaces them with live inputs

This is consistent with the architectural change from “frozen prefix rollout” to “dynamic flat-input bridge”.

## Backend trace difference

Frozen compiled load:
- completes
- follows `main/main_ane/...`
- produces `main_ane/model.anehash` and `H13G.e5`

Dynamic compiled load:
- times out before `after_load`
- follows `main/multiprocedure/...`
- later also touches `main/main_bnns/...`

Interpretation:
- the dynamic graph appears to be lowered into a mixed backend path rather than the direct frozen `main_ane` path
- the most plausible reason is not a single exotic operator, but the combination of:
  - much larger live input surface
  - runtime fp32/int -> fp16 casting
  - runtime mask/position preparation around the rollout core

## Current best hypothesis

The structures most likely triggering `multiprocedure` are:

1. the 40-input flat-prefix interface itself
2. the runtime construction of attention-mask / position-id support tensors
3. the added runtime cast shell around live KV/state inputs

In short:
- dynamic export no longer looks like a single frozen rollout kernel with one input
- it looks like a small runtime preprocessor attached to the rollout kernel
- that boundary change is the strongest current explanation for why Core ML lowers it through `multiprocedure` instead of the simpler `main_ane` path

## New ablation: dynamic fp16

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16.mlpackage`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16_compiled_cpu_and_ne_trace.json`
- `openpi/artifacts/runtime_compiled/rollout8_dynamic_fp16_compiled_trace.md`

Observed:
- the dynamic fp16 package still lowers through `main/multiprocedure/...`
- but its compiled `CPU_AND_NE` load completes:
  - `load_sec = 92.740236`

Meaning:
- removing the runtime cast shell is **not sufficient** to move the graph off `multiprocedure`
- therefore, runtime casts are not the sole trigger
- but runtime casts do appear to matter for viability and/or load cost, because the fp16 dynamic variant completes where the earlier fp32 dynamic variant timed out

Refined hypothesis:
1. the primary trigger for `multiprocedure` is more likely the large flat-input interface plus dynamic prefix-preparation logic
2. the runtime cast shell is more likely a secondary contributor to load instability / extra load cost

## What this does not prove

This is still a hypothesis, not a source-level proof.

We have not yet isolated which of the three differences is individually sufficient to trigger `multiprocedure`.

To prove causality, the next experiments would need to ablate one dimension at a time, for example:
- keep flat inputs but pre-bake masks/position ids
- keep dynamic KV inputs but move them to fp16 externally
- reduce input count by packing KV/state into fewer tensors

## New ablation: packed KV inputs + fp16

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_fp16_compiled_cpu_and_ne_trace.json`

Observed:
- input surface drops from `40` inputs to `6`:
  - `x_init`
  - `prefix_pad_masks`
  - `prefix_offsets`
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- packed dynamic `CPU_AND_NE` compiled load completes:
  - `load_sec = 93.369508`
- but it still lowers through:
  - `main/multiprocedure/...`
- and still materializes:
  - `main/main_bnns/...`

Meaning:
- reducing input count alone is **not sufficient** to move the graph off `multiprocedure`
- but reducing the flat-input surface does appear to improve viability, because the packed fp16 variant completes reliably

Refined hypothesis after packed ablation:
1. the strongest remaining trigger is now the runtime prefix-preparation shell:
   - dynamic mask construction
   - dynamic position-id construction
2. large input count is still relevant for cost, but it is not the sole reason the graph lands in `multiprocedure`
3. runtime casts and flat-input explosion both behave more like amplifiers than sole root causes

## New ablation: packed KV + frozen mask/offset auxiliaries

Artifacts:
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.mlpackage`
- `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16.json`
- `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_packed_constaux_fp16_compiled_cpu_and_ne_trace.json`

Observed:
- input surface drops further from `6` to `4`:
  - `x_init`
  - `state_workaround`
  - `key_cache_packed`
  - `value_cache_packed`
- `prefix_pad_masks` and `prefix_offsets` are frozen into the graph
- `CPU_AND_NE` compiled load completes:
  - `load_sec = 82.776251`
- the path now materializes through:
  - `main/main_ane/...`
- final cache still shows a side `main/main_bnns/...` subtree, but the primary ANE path is no longer `multiprocedure`

Meaning:
- this is the first ablation that actually moves the dynamic-style graph off `multiprocedure`
- therefore, the strongest currently supported trigger is the runtime prefix-preparation shell, especially:
  - runtime mask construction
  - runtime position-id construction

Updated conclusion:
1. input-surface explosion matters, but by itself it does not explain `multiprocedure`
2. runtime casts matter, but by themselves they do not explain `multiprocedure`
3. dynamic mask / position-id preparation is now the strongest candidate root cause
