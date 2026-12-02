---
name: pygas-check-gpumd-contract
description: Validate pyGAS `.pt`, `.pt2`, or manifest artifacts against GPU-Sampling ABIs and generate safe `GAScfg.yaml` plus `run.in` snippets. Use for schema, dtype, shape, capacity, toolchain, route, neighbor, or deployment checks.
---

# Check the pyGAS-GPUMD Contract

## Artifact formats

Accept `.pt`, `.pt2`, or `GASCVModel.manifest.json`. Validate the artifact formats selected by the task; new v2 builds retain their default TorchScript/AOTI bundle. For `.pt2`, require the sibling manifest and verify artifact hash, ordered names, PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, compute capability, atom/CV dimensions, and history/neighbor/OPES capacities. Any mismatch is a hard error, not a fallback. For a new AOTI deployment, relevant exporter/ABI/loader changes, or requested backend parity, compare eager, `.pt`, Python `.pt2`, and independent C++ `.pt2` outputs at the applicable deployment stage. A check of an existing TorchScript-only model does not require creating an AOTI artifact.

Read [references/gpumd-contract.md](references/gpumd-contract.md). Validate the serialized artifact that GPUMD will actually load, not only the Python module before saving. Distinguish configuration drafts, completed bundle handoffs, target-runtime validation, and production readiness. If an applicable target check cannot run, record it as `blocked` or `not_run` and complete independent checks; do not claim that its gate passed. Skill selection alone does not authorize a simulation run.

## Validate a model

Run `python agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py MODEL STRUCTURE --mode bias|cvonly|monitor|opes --cutoff RC --cv-size D` from the repository root, or use the absolute script path from the installed wheel. `MODEL` can be the selected `.pt`, `.pt2`, or manifest. The validator defaults to CPU. For AOTI execution add `--device cuda` on the matching CUDA host. For OPES pass `--kernel-capacity K` using the deployed `opes_max_kernels`; for AOTI this must equal the fixed package capacity.

Choose `bias` for `MetaDProcedure`/`WTMetaDProcedure`, `cvonly` for `CVOnlyProcedure`, `monitor` for the stopping model `TorchPathSampling`, and `opes` for `OPESProcedure`. Use `--mode cvonly` for the GPU-Sampling observation keyword `Monitor`. With a bare TorchScript artifact, bias and CV-only outputs share the same fields. Explicit `cvonly` also checks zero bias, forces and virial.

Require successful load and forward execution; finite tensors; exact required keys; scalar bias or status; matching `cv_size`; `(N,3)` forces and nine virial values for bias/CV-only/OPES; and one-dimensional `commitor` for monitor. OPES validation must also initialize the requested kernel capacity and verify every exact-state tensor and metadata field. A CV-only model can use the `GASMD` route with zero bias, but it is not a path/FFS monitor.

## Generate configuration

Run `python agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py STRUCTURE GAScfg.yaml --mode bias|cvonly|path|ffs|opes --cv-size D --neighbor-rc RC --max-neighbors K --model MODEL`. Use the selected `.pt` or `.pt2` path in the run line. For `.pt2`, keep the matching sidecar in the same directory. Choose `K` from measured neighbor counts with a safety margin. Match history, edge, and OPES capacities to the artifact manifest where applicable.

`cv_storage_interval`, `cv_change_interval`, and `cv_log_interval` must be positive. Zero disables periodic debug or OPES state output for the respective intervals. Format-2 OPES builds still save the restart pair at segment end and a configured status stop. Verify the paired state and atomic file by deterministic replay when restart validation is in scope. Use `--opes-restart` to insert the checkpoint path in the run line and apply the [OPES restart instructions](../pygas-opes/references/opes-contract.md#output-files).

Audit the generated config and emit the matching `run.in` line. Check the user-designated GPU-Sampling source revision before calling a runtime risk current; identify applicable source-verified risks and distinguish historical or unverified warnings. Preserve existing configuration unless its replacement is authorized; an `--overwrite` flag alone is not permission.

Return the requested-stage validation JSON, config or draft, run line, exact source model/structure, and outstanding target-runtime checks. Preserve required GPU smoke, neighbor parity, and restart gates before a production-ready claim. Do not relabel a draft as a validated deployment or run an unrequested MD calculation merely to complete the return list.
