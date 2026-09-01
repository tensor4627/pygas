---
name: pygas-build-bias-model
description: Design, implement, script, save, and test pyGAS TorchScript bias models for GPUMD, including ordinary and well-tempered metadynamics, periodic CV MetaD, harmonic umbrella sampling, flexible walls, and combinations of CV layers. Use when a user needs a MetaD or umbrella `.pt`, a reproducible build script, CV/bias dimension debugging, or conversion of a scientific CV definition into the pyGAS static graph. Use pygas-opes instead for PLUMED-style OPES.
---

# Build a pyGAS Bias Model

For new OPES_METAD, OPES_METAD_EXPLORE, or flooding work, stop and route to `$pygas-opes`. The `OPESGaussianBias` classes in `base.bias` are legacy append-only KDE approximations, not the independent PLUMED-style OPES state ABI.

Read [references/bias-model-contract.md](references/bias-model-contract.md) before editing or generating a model. Start from the closest file in `assets/`, but replace its scientific choices rather than merely renaming it.

## Specify the model

Record the reference structure and atom order; PBC/cell; type filter; CV formulas, groups, switches, cutoffs, units, and reductions; bias family and parameters; `cv_dim`; neighbor cutoff; output path; build device/dtype; and optional internal CV dtype.

Reject dimension mismatches before scripting. `now_cv`, `sigma`, `scale`, `cv_wrap`, and `GAScfg.yaml:cv_size` must describe the same ordered components.

## Build a static graph

1. Compose `base.neighbor`, `base.colvar`, `base.switch`, and `base.bias` modules inside a concrete procedure subclass.
2. Use `PCVectorTypesFilter` for ordered chemical bond pairs; otherwise use `PCVectorLB`.
3. Reduce per-atom or per-edge CVs deliberately and concatenate fixed-size one-dimensional tensors in documented order.
4. Use `WTMetaDProcedure` when a bias consumes `bias_traj`; use `MetaDProcedure` only when `_cal_bias` needs no bias history.
5. Add `0 * pos.sum() + 0 * cell.sum()` only for a deliberately unused differentiable input, never to hide an accidentally disconnected CV.
6. Register persistent tensors as buffers. Keep classes at module scope and compile with `torch.jit.script`, never `trace`.
7. Save the build script beside the `.pt`.

The repository GUI (`pygas gui --open`) can generate a static starting script for standard layers. Audit its reducer, procedure class, dimensions, paths, neighbor test, and bias semantics before treating generated code as final.

## Represent umbrella sampling

For `0.5*k*(s-c)^2`, construct `FlexibleWallBias` with equal lower/upper bounds `c`, equal lower/upper constants `k`, and zero step/growth tensors. Use `MetaDProcedure`; a fixed umbrella ignores history values.

## Close the build

Invoke `$pygas-check-gpumd-contract` with the saved model and representative structure. Require successful reload, finite outputs, exact keys/shapes, correct `cv_size`, and a real cutoff neighbor list. Perturb a coordinate away from a switch discontinuity and check the force direction against `-dV/dx`.

Return the build script, `.pt`, CV order and units, bias parameters, required cutoff, config, validation result, and remaining physical assumptions.
