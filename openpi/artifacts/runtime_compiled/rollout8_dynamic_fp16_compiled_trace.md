# rollout8 dynamic fp16 compiled CPU_AND_NE trace

Date: 2026-03-07

Artifacts:
- package: `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16.mlpackage`
- metadata: `openpi/artifacts/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16.json`
- trace: `openpi/artifacts/runtime_compiled/rollout8_pi0_base_bf16_aloha_obs_dynamic_fp16_compiled_cpu_and_ne_trace.json`

## Result

The dynamic fp16 variant still lowers through the `multiprocedure` path, but unlike the original dynamic fp32 variant, the compiled `CPU_AND_NE` load completes.

Observed:
- `status = completed`
- `stage = after_load`
- `load_sec = 92.740236`

Observed backend materialization:
- `.../main/multiprocedure/ane_mil_model/model.mil`
- `.../main/multiprocedure/ane_mil_model/weights1.bin`
- `.../main/multiprocedure/model.anehash`
- `.../main/main_bnns/bnns_program.bnnsir`
- `.../H13G.bundle/H13G.e5`

## Meaning

This ablation changes the earlier hypothesis.

What it shows:
- removing the fp32->fp16 runtime cast shell is **not sufficient** to move the graph off `multiprocedure`
- therefore, runtime casts are **not** the sole trigger for `multiprocedure`
- however, removing that cast shell appears to improve compiled-load viability enough for `CPU_AND_NE` load to finish on this machine/runtime

Current refined hypothesis:
- likely trigger for `multiprocedure`:
  - large flat-input surface itself
  - plus dynamic mask / position construction
- likely contributor to load instability / extra cost:
  - runtime cast shell on live KV/state inputs
