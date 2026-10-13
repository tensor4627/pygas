---
name: pygas-check-gpumd-contract
description: Validate pyGAS `.pt`, `.pt2`, or manifest artifacts against GPU-Sampling ABIs and generate safe `GAScfg.yaml` plus `run.in` snippets. Use for schema, dtype, shape, capacity, toolchain, route, neighbor, or deployment checks.
---

# Check the pyGAS-GPUMD Contract

## Artifact formats

Accept `.pt`, `.pt2`, or `GASCVModel.manifest.json`. Validate the artifact formats selected by the task; new v2 builds retain their default TorchScript/AOTI bundle. For `.pt2`, require the sibling manifest and verify artifact hash, ordered names, PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, compute capability, atom/CV dimensions, and history/neighbor/OPES capacities. Any mismatch is a hard error, not a fallback. For a new AOTI deployment, relevant exporter/ABI/loader changes, or requested backend parity, compare eager, `.pt`, Python `.pt2`, and independent C++ `.pt2` outputs at the applicable deployment stage. A check of an existing TorchScript-only model does not require creating an AOTI artifact.

Read [references/gpumd-contract.md](references/gpumd-contract.md). Validate the serialized artifact that GPUMD will actually load, not only the Python module before saving. Distinguish configuration drafts, completed bundle handoffs, target-runtime validation, and production readiness. If an applicable target check cannot run, record it as `blocked` or `not_run` and complete independent checks; do not claim that its gate passed. Skill selection alone does not authorize a simulation run.

## Validate a model

Run from the repository root: `python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py MODEL.pt STRUCTURE --mode bias|cvonly|monitor|opes --cutoff RC --cv-size D [--kernel-capacity K]`. Use the selected `.pt`, `.pt2`, or manifest path in place of `MODEL.pt`; resolve task paths before changing the working directory. Pass the mode explicitly: `bias` for `MetaDProcedure`/`WTMetaDProcedure`, `cvonly` for `CVOnlyProcedure`, `monitor` for `TorchPathSampling`, and `opes` for `OPESProcedure`. `auto` safely detects monitor output, but bias and CV-only intentionally share the GASMD ABI and cannot be distinguished from one forward result.

Require successful load and forward execution; finite tensors; exact required keys; scalar bias or status; matching `cv_size`; `(N,3)` forces and nine virial values for bias/CV-only/OPES; and one-dimensional `commitor` for monitor. OPES validation must also initialize the requested kernel capacity and verify every exact-state tensor and metadata field. A CV-only model can use the `GASMD` route with zero bias, but it is not a path/FFS monitor.

## Generate configuration

Run from the repository root: `python agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py STRUCTURE GAScfg.yaml --mode bias|cvonly|path|ffs|opes --cv-size D --neighbor-rc RC --max-neighbors K [--model MODEL.pt|MODEL.pt2]`. Emit the selected deployment artifact in the run line; manifests are offline-tool inputs. Choose `K` from a measured safety margin, not atom count folklore. `cv_storage_interval`, `cv_change_interval`, and `cv_log_interval` must be positive. `debug_interval` and `opes_state_interval` may be zero to disable their respective periodic output; negative values are invalid. For OPES exact continuation, require positive, paired state/restart intervals and deterministic restart replay; do not use disabled checkpoint output to bypass that gate. Also audit kernel capacity and flooding stop settings.

Audit the generated config and emit the matching `run.in` line. Check the user-designated GPU-Sampling source revision before calling a runtime risk current; identify applicable source-verified risks and distinguish historical or unverified warnings. Preserve existing configuration unless its replacement is authorized; an `--overwrite` flag alone is not permission.

Return the requested-stage validation JSON, config or draft, run line, exact source model/structure, and outstanding target-runtime checks. Preserve required GPU smoke, neighbor parity, and restart gates before a production-ready claim. Do not relabel a draft as a validated deployment or run an unrequested MD calculation merely to complete the return list.
