---
name: pygas-build-monitor-model
description: Build and validate pyGAS `.pt` and optional `.pt2` monitor models for GPUMD path and forward-flux sampling. Use for committors, basin/stage status rules, monitor ABI artifacts, or stopping/logging diagnostics.
---

# Build a pyGAS Monitor Model

## Scope and prerequisites

Reuse state definitions, groups, thresholds and boundary conventions already specified in the task, source/configuration, or prior user authorization. Record their source, review the template against them, and ask only for missing definitions that change the state machine. Label illustrative values for a user-delegated demonstration.

Check the requested checkout/revision for `TorchPathSampling` and, for dual-format work, `base.artifact.export_model_bundle`. Preserve the user's checkout. Run relevant local model/boundary tests for code changes; changes affecting the GPU ABI or runtime stopping also require target GPU/runtime checks. Build-only work does not automatically start MD, and missing target runtime evidence must remain explicit.

## Dual artifact build

For full v2 dual-format delivery or a task requesting AOTI, use `export_model_bundle(..., route="monitor")` with the requested artifact formats while preserving the scripted dictionary ABI. Explicit TorchScript-only work does not generate an AOTI artifact. The AOTI ABI is `positions, cell, side_array -> status, commitor`. Record the complete status vocabulary and boundary inclusivity in the manifest; require exact integer status and test committors at both sides of every boundary. Compare `.pt` and `.pt2` for requested dual-backend delivery or relevant exporter/ABI changes.

Read [references/monitor-contract.md](references/monitor-contract.md), then adapt the template in `assets/`. Treat monitor models as a separate ABI from bias and offline-CV models.

## Define the scientific state machine

Document each `commitor` component, unit, atom group, reducer, phase boundary, boundary inclusivity, and scalar `status` code. Preserve the deployed misspelling `commitor` in the output dictionary.

Do not infer stage semantics from a desired FFS algorithm. Inspect the user-designated sibling GPUMD branch read-only (currently `GPU-Sampling-dev`, unless explicitly changed), and record branch, commit, date, relevant paths and whether uncommitted changes affect the evidence. Verify its overload routing, `target_stage` parsing and status handling. The reference's historical limitation list is a checklist to reverify, not proof of current behavior. If the designated branch is unavailable, mark runtime verification pending, ask for its location, and continue independent model/state-table work; do not switch or modify the sibling checkout.

## Build the model

1. Subclass `TorchPathSampling` and implement `_cal_commitor(pos, cell, side_array)`.
2. Return scalar status and a one-dimensional fixed-length float64 `commitor` tensor.
3. Keep the model free of MetaD history keys and bias outputs.
4. Register atom indices, atomic numbers, references, thresholds, and scale tensors as buffers.
5. Script, save, reload, and run the model on representative structures from every basin and at every boundary.

## Close the route

For a model build, verify the saved/reloaded model's exact keys, scalar status, fixed commitor length, finite values, atom order, neighbor coverage, and full status truth table. For a GPUMD handoff, run `$pygas-check-gpumd-contract --mode monitor`, check `commitor.numel() == GAScfg.yaml:cv_size`, and generate the correct `PathSampling model.pt GAScfg.yaml` or `FFSampling model.pt GAScfg.yaml` line. Validate actual runtime stopping before claiming deployed stopping semantics.

Return the requested artifacts, build script, state table, CV order/units and validation results; include config, run line and revision-qualified C++ limitations for a GPUMD handoff. V2 dual-format delivery retains both artifacts and boundary parity checks; report unavailable capabilities or AOTI validation failures without silent fallback or an unsupported completion claim.
