---
name: pygas-build-cv-model
description: Build and test pyGAS `CVOnlyProcedure` models as compatible `.pt` and optional `.pt2` artifacts. Use for zero-bias GPUMD observation, offline structure/per-atom CV evaluation, or separation from bias and monitor ABIs.
---

# Build a pyGAS CV-Only Model

## Scope and prerequisites

Reuse scientific definitions and output metadata from the current task, source/configuration, and prior user authorization. Record their source and ask only for missing choices that change the requested meaning. Review template values and replace unrelated examples before production use; label illustrative values when the user delegates a demonstration.

Check the requested checkout/revision for `CVOnlyProcedure` and, for dual-format work, `pygas.export.export_model_bundle`. Do not infer availability from a branch name or silently change the user's checkout. Report unavailable capabilities for the affected route and continue independent authorized work.

Separate an offline model build, trajectory annotation, and GPUMD logging handoff. Run relevant local tests for code changes, including GPU/ABI checks when the changed contract requires them. An offline deliverable does not automatically require MD, a trajectory, or a deployment environment; do not claim GPUMD readiness without target validation.

## Dual artifact build

Workflow v1 continues to save only `.pt`. Full v2 workflows default to both formats; explicit single-format tasks retain their requested formats. When AOTI is included, use `export_model_bundle(..., route="cvonly")` with that selection; keep the same six ordered Bias/CVOnly inputs and four outputs even though history is unused. Test empty history and empty/one-edge neighbor lists for the selected artifact. Keep any requested `.pt2` with its manifest and perform TorchScript/AOTI comparison for the applicable parity or deployment gate.

Read [references/cvonly-contract.md](references/cvonly-contract.md), then adapt `assets/build_cvonly_cn.py`.

## Declare output metadata

For every output declare component name, level (`structure` or `atom`), shape, unit, reducer, atom group/order, neighbor cutoff, and periodic convention. Do not infer level only from a length-`N` vector.

## Build and close

1. Subclass `CVOnlyProcedure` and implement `_cal_cv(pos, cell, side_array)`.
2. Return a tensor with stable shape for every frame. Set `cv_dim` to total flattened values expected by validation/history allocation.
3. Register all persistent indices, types, references, and scales as buffers.
4. Script, save, reload, and validate the CV-only ABI and declared output metadata on representative structures. For GPUMD logging/handoff, additionally run `$pygas-check-gpumd-contract --mode cvonly` and target CUDA/LibTorch checks.
5. When trajectory annotation is requested, use `$pygas-analyze-trajectory` with explicit `--attach` derived from the declared output level. Resolve an ambiguous level before attachment; a model-only task may return a suggested command without executing annotation.

For GPUMD logging, the config helper offers zero-bias `GASMD`. A GPU-Sampling build with `Monitor` can also log a CV-only model at the requested interval, without adding a force or a Gaussian history. See the [contract](references/cvonly-contract.md#abi-separation) for the config and log schema. Use `$pygas-build-monitor-model` when the goal is to stop on a basin or an FFS interface.

Return the requested artifacts, build script, output manifest, cutoff, units, and validation results; include annotation outputs/command or GPUMD config/run line when requested. V2 dual-format delivery still requires `.pt`, `.pt2`, manifest and applicable parity checks; report an AOTI blocker explicitly without silently changing the selected backend or declaring dual-format work complete.
