---
name: pygas-build-bias-model
description: Build and validate compatible TorchScript `.pt` and optional AOTInductor `.pt2` pyGAS MetaD, WTMetaD, wall, or umbrella bias artifacts. Use for reproducible bias deployment, CV/bias debugging, or static graph conversion; use pygas-opes for PLUMED-style OPES.
---

# Build a pyGAS Bias Model

## Scope and prerequisites

Reuse scientific choices already specified in the current task, source/configuration, or prior user authorization. Review their applicability and record their source; ask only for missing choices that change the requested scientific meaning. For a user-delegated demonstration, choose and label illustrative values.

Check the requested checkout/revision for the required procedure and exporter APIs before using them. Dual-format work requires `pygas.export.export_model_bundle`; a branch name alone does not prove availability. Preserve the user's checkout and report unavailable capabilities for the affected route while completing independent authorized work.

Build and validate the requested model. Run relevant local tests for code changes, including target GPU/history checks when the changed contract requires them. A GPUMD handoff additionally requires target-environment validation and configuration; a build or offline task does not automatically start MD or downstream analysis. Report unavailable required checks explicitly and do not claim readiness beyond completed validation.

## Dual artifact build

For a full v2 dual-format workflow or a task requesting AOTI, use `export_model_bundle(..., route="bias")` with the requested formats. Keep the matching-stem manifest beside `.pt2`. Record history and neighbor upper bounds and test counts `0`, `1`, and the maximum. Use only TorchScript for the stateful cache, CV neighbor-list or Grid variants listed in the bias contract. Use a compatible TorchScript build when the selected deployment is TorchScript-only.

For new OPES_METAD, OPES_METAD_EXPLORE, or flooding work, continue the user's task under `$pygas-opes` without an additional routing confirmation. The `OPESGaussianBias` classes in `pygas.base.bias` are legacy append-only KDE approximations, not the independent PLUMED-style OPES state ABI.

Read [references/bias-model-contract.md](references/bias-model-contract.md) before editing or generating a model. Start from the closest file in `assets/`; review every scientific choice, preserve task-supported values, and replace unrelated example values before production use.

## Specify the model

Record the reference structure and atom order; PBC/cell; type filter; CV formulas, groups, switches, cutoffs, units, and reductions; bias family and parameters; `cv_dim`; neighbor cutoff; output path; build device/dtype; and optional internal CV dtype.

Reject dimension mismatches before scripting. `now_cv`, `sigma`, `scale`, `cv_wrap`, and `GAScfg.yaml:cv_size` must describe the same ordered components.

## Build a static graph

1. Compose `pygas.base.neighbor`, `pygas.base.colvar`, `pygas.base.switch`, and `pygas.base.bias` modules inside a concrete procedure subclass.
2. Use `PCVectorTypesFilter` for ordered chemical bond pairs; otherwise use `PCVectorLB`.
3. Reduce per-atom or per-edge CVs deliberately and concatenate fixed-size one-dimensional tensors in documented order.
4. Use `WTMetaDProcedure` when a bias consumes `bias_traj`; use `MetaDProcedure` only when `_cal_bias` needs no bias history.
5. The current bias procedures return zero derivatives for unused structural inputs. Verify that every intended CV contribution remains connected to the force or cell derivative. Retain a legacy zero-valued dependency only if an older scripted procedure needs it.
6. Register persistent tensors as buffers. Keep classes at module scope and compile with `torch.jit.script`, never `trace`.
7. Save the build script beside the selected artifacts.

The repository GUI (`pygas gui --open`) can generate a static starting script for standard layers. Audit its reducer, procedure class, dimensions, paths, neighbor test, and bias semantics before treating generated code as final.

## Represent umbrella sampling

For `0.5*k*(s-c)^2`, construct `FlexibleWallBias` with equal lower/upper bounds `c`, equal lower/upper constants `k`, and zero step/growth tensors. Use `MetaDProcedure`; a fixed umbrella ignores history values.

## Close the build

For a model build, require successful save/reload, finite outputs, exact keys/shapes, correct `cv_size`, and representative inputs with a real cutoff neighbor list. Perturb a coordinate away from a switch discontinuity and check the force direction against `-dV/dx`. For a GPUMD handoff, invoke `$pygas-check-gpumd-contract` with the saved model and representative structure and validate the target CUDA/LibTorch environment.

Return the requested artifacts, build script, CV order and units, bias parameters, required cutoff, validation results, and remaining physical assumptions; include config and run line for a GPUMD handoff. For requested v2 dual-format delivery, require both formats and their applicable parity checks; an AOTI blocker must remain visible rather than silently reducing the deliverable to `.pt`.
