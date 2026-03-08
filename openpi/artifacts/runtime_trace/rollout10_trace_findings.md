# rollout10 Core ML runtime trace findings

Date: 2026-03-06
Model: /Users/fbsh/ane-openpi/openpi/artifacts/rollout10_pi0_base_bf16_aloha_obs_frozen.mlpackage

## cpu_only

Trace JSON:
- /Users/fbsh/ane-openpi/openpi/artifacts/runtime_trace/rollout10_trace_cpu_only.json

Confirmed behavior:
- MLModel(...) load completed
- child-reported load_sec ~= 69.118
- the temp compiled package was created under TMPDIR using the unique input model basename

Confirmed TMPDIR path pattern:
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_f1b17677182f.mlmodelc
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_f1b17677182f.mlmodelc/model.mil
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_f1b17677182f.mlmodelc/coremldata.bin
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_f1b17677182f.mlmodelc/analytics/coremldata.bin

Confirmed cache-side path pattern:
- /Users/fbsh/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/25D125/2D78A8DED3D7C4EB2C9602D1E3F8E62A145324A5EFA32129214BAD3A73E00A46/FF98E0A290EEAFC3F9952A4A4B548EBDC724FBFC5008110F4392064B49511E03.bundle/H13G.bundle/main/main_bnns/bnns_program.bnnsir
- /Users/fbsh/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/25D125/2D78A8DED3D7C4EB2C9602D1E3F8E62A145324A5EFA32129214BAD3A73E00A46/FF98E0A290EEAFC3F9952A4A4B548EBDC724FBFC5008110F4392064B49511E03.bundle/H13G.bundle/H13G.e5

Interpretation:
- cpu_only creates a TMPDIR-local .mlmodelc tree tied to the model basename
- system cache activity also appears under org.python.python/com.apple.e5rt.e5bundlecache
- at least one concrete backend artifact is bnns_program.bnnsir, suggesting BNNS-oriented compilation/output on this path

## cpu_and_ne

Trace JSON:
- /Users/fbsh/ane-openpi/openpi/artifacts/runtime_trace/rollout10_trace_cpu_and_ne.json

Confirmed behavior:
- MLModel(...) load did not finish within the trace window
- the temp compiled package was still created under TMPDIR using the unique input model basename

Confirmed TMPDIR path pattern:
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_b1431f8ea6d0.mlmodelc
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_b1431f8ea6d0.mlmodelc/model.mil
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_b1431f8ea6d0.mlmodelc/coremldata.bin
- /private/var/folders/sd/ryn7f7613mj3cdgb_cc_mk_80000gn/T/rollout10_pi0_base_bf16_aloha_obs_frozen_b1431f8ea6d0.mlmodelc/analytics/coremldata.bin

Confirmed cache-side path pattern:
- /Users/fbsh/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/25D125/94D3E184E1F73F27DEC66312B58629D58762D1E11169969846E8C3BABF6BAD7F/E3EC7BCE1D5348A55DD01BD8CD5D0B608C0E6A7F07D97E9F45D77F2A6C19921A.tmp.24528_4347759024.bundle/H13G.bundle/main/main_ane/ane_mil_model/model.mil
- /Users/fbsh/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache/25D125/94D3E184E1F73F27DEC66312B58629D58762D1E11169969846E8C3BABF6BAD7F/E3EC7BCE1D5348A55DD01BD8CD5D0B608C0E6A7F07D97E9F45D77F2A6C19921A.tmp.24528_4347759024.bundle/H13G.bundle/main/main_ane/ane_mil_model/weights1.bin

Interpretation:
- cpu_and_ne also creates a TMPDIR-local .mlmodelc tree tied to the model basename
- unlike cpu_only, the cache-side trace clearly reaches a main_ane/ane_mil_model subtree
- this strongly suggests the runtime is attempting ANE-targeted compilation/materialization before load completes
- the load-time instability is therefore consistent with an ANE-specific compile/load bottleneck, not just generic Core ML temp packaging
