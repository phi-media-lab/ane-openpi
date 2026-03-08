# rollout8 compiled CPU_AND_NE trace comparison

Date: 2026-03-07

Artifacts:
- dynamic trace: `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_compiled_cpu_and_ne_trace.json`
- frozen trace: `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_frozen_compiled_cpu_and_ne_trace.json`

## Result

Same machine, same `rollout8 + aloha_obs`, same `CPU_AND_NE` compiled-model load.
The difference is not rollout depth or observation size.
The difference is prefix binding:

- frozen prefix: load completes
- dynamic flat-input prefix: load times out

## Frozen path

Status:
- `completed`
- `load_sec = 69.094870`
- child reaches `stage = after_load`

Observed backend materialization:
- `.../main/main_ane/ane_mil_model/model.mil`
- `.../main/main_ane/ane_mil_model/weights1.bin`
- `.../main/main_ane/model.anehash`
- `.../H13G.bundle/H13G.e5`

Interpretation:
- frozen `rollout8` follows the direct `main_ane` path and eventually produces the expected compiled ANE bundle artifacts.

## Dynamic path

Status:
- `timeout`
- child remains at `stage = before_load`
- no `load_sec`

Observed backend materialization:
- `.../main/multiprocedure/ane_mil_model/model.mil`
- `.../main/multiprocedure/ane_mil_model/weights1.bin`
- `.../main/multiprocedure/model.anehash`
- `.../main/main_bnns/bnns_program.bnnsir`

Interpretation:
- dynamic `rollout8` does not follow the same backend path as frozen `rollout8`
- it appears to go through a `multiprocedure` path and eventually also touches `main_bnns`
- the load never reaches `after_load` within the trace window

## Meaning

The current blocker is now narrower than before:

- this is not a generic `CPU_AND_NE` failure on `rollout8`
- frozen `rollout8` is still viable
- the blocker is specific to the dynamic flat-input bridge
- the strongest current hypothesis is that dynamic prefix binding pushes Core ML into a different compiled backend path (`multiprocedure`) that does not stabilize on this machine/runtime
